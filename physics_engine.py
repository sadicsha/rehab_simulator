import numpy as np
import pandas as pd

class RehabPhysicsEngine:
    def __init__(self, weight_kg, gravity_scale=1.0):
        self.weight = weight_kg
        self.g_scale = gravity_scale
        self.g = 9.81 * gravity_scale
        
        # Biomechanical segment anthropometry (based on standard physiological ratios)
        # Thigh segment
        self.L1 = 0.45  # length in meters
        self.m1 = 0.10 * weight_kg  # mass is ~10% of body weight
        self.com1 = 0.43 * self.L1  # center of mass from hip joint
        self.I1 = (1/12) * self.m1 * (self.L1**2)  # moment of inertia
        
        # Shin/Foot segment
        self.L2 = 0.43  # length in meters
        self.m2 = 0.06 * weight_kg  # mass is ~6% of body weight
        self.com2 = 0.43 * self.L2  # center of mass from knee joint
        self.I2 = (1/12) * self.m2 * (self.L2**2)  # moment of inertia

    def simulate_leg_extension(self, max_rom_deg=90.0, speed_deg_sec=45.0, duration_sec=4.0, hz=50):
        """
        Simulates a seated leg extension: knee extends from 90° flexion to 0° (full extension) and back.
        Hip is fixed at 90° flexion.
        Angles are measured relative to the horizontal:
        - Thigh is horizontal (0°)
        - Shin starts vertical (-90° flexion) and extends towards horizontal (0°)
        """
        dt = 1.0 / hz
        timesteps = int(duration_sec * hz)
        time = np.linspace(0, duration_sec, timesteps)
        
        results = []
        
        # Profile movement: sinusoidal angular trajectory to make it smooth and realistic
        # Extend from -90 deg to -(90 - max_rom_deg) and back to -90 deg
        rom_rad = np.radians(max_rom_deg)
        start_angle = -np.pi / 2.0  # -90 deg (hanging straight down)
        
        for t in time:
            # Sinusoidal trajectory: angle = start_angle + rom/2 * (1 - cos(2*pi*t/duration))
            # This ensures smooth start, peak extension at half duration, and smooth return
            theta2 = start_angle + (rom_rad / 2.0) * (1.0 - np.cos(2 * np.pi * t / duration_sec))
            
            # Derivatives
            omega2 = (rom_rad / 2.0) * (2 * np.pi / duration_sec) * np.sin(2 * np.pi * t / duration_sec)
            alpha2 = (rom_rad / 2.0) * ((2 * np.pi / duration_sec)**2) * np.cos(2 * np.pi * t / duration_sec)
            
            # Leg extension kinematics (Seated, thigh theta1 is fixed at 0 deg)
            theta1 = 0.0
            
            # Positions
            hip_x, hip_y = 0.0, 0.0
            knee_x = self.L1 * np.cos(theta1)
            knee_y = self.L1 * np.sin(theta1)
            
            # Ankle position
            ankle_x = knee_x + self.L2 * np.cos(theta1 + theta2)
            ankle_y = knee_y + self.L2 * np.sin(theta1 + theta2)
            
            # Forces and torques using inverse dynamics on the shin segment
            # Gravitational force on shin COM
            Fg = self.m2 * self.g
            
            # Shin COM position & accelerations
            # x_com = L1*cos(theta1) + com2*cos(theta1 + theta2)
            # y_com = L1*sin(theta1) + com2*sin(theta1 + theta2)
            # Since theta1 = 0: x_com = L1 + com2*cos(theta2), y_com = com2*sin(theta2)
            # Derivative details:
            # vx_com = -com2*sin(theta2)*omega2
            # vy_com = com2*cos(theta2)*omega2
            # ax_com = -com2*(cos(theta2)*omega2^2 + sin(theta2)*alpha2)
            # ay_com = com2*(-sin(theta2)*omega2^2 + cos(theta2)*alpha2)
            
            ax_com = -self.com2 * (np.cos(theta2) * (omega2**2) + np.sin(theta2) * alpha2)
            ay_com = self.com2 * (-np.sin(theta2) * (omega2**2) + np.cos(theta2) * alpha2)
            
            # Equation of motion:
            # F_knee_x = m2 * ax_com
            # F_knee_y = m2 * ay_com - m2 * (-g) = m2 * (ay_com + g)
            F_knee_x = self.m2 * ax_com
            F_knee_y = self.m2 * (ay_com + self.g)
            
            # Knee Joint torque (T_knee)
            # T_knee - Fg * com2 * cos(theta2) = I2 * alpha2
            # Fg points downwards, moment arm is com2 * cos(theta2)
            # T_knee = I2 * alpha2 + m2 * g * com2 * cos(theta2)
            # Note: since theta2 is negative (in quadrant 4), cos(theta2) is positive.
            # As shin lifts (theta2 -> 0), gravity torque increases.
            torque_knee = self.I2 * alpha2 + self.m2 * self.g * self.com2 * np.cos(theta2)
            
            # Rotate forces to shin coordinate system to get Shear and Compression forces
            # Angle of shin segment is theta2 relative to horizontal
            # Compression force (along the tibia, pulling shin into knee joint)
            # Shear force (perpendicular to tibia, loading ACL/PCL)
            cos_t2 = np.cos(theta2)
            sin_t2 = np.sin(theta2)
            
            # F_knee_x and F_knee_y are reaction forces acting on the shin at the knee
            # Compression is along the shin vector: cos(theta2)*Fx + sin(theta2)*Fy
            # Shear is perpendicular to shin: -sin(theta2)*Fx + cos(theta2)*Fy
            compression_n = abs(F_knee_x * cos_t2 + F_knee_y * sin_t2)
            shear_n = abs(-F_knee_x * sin_t2 + F_knee_y * cos_t2)
            
            results.append({
                "time": t,
                "hip_x": hip_x, "hip_y": hip_y,
                "knee_x": knee_x, "knee_y": knee_y,
                "ankle_x": ankle_x, "ankle_y": ankle_y,
                "knee_angle_deg": np.degrees(theta2) + 90.0, # Flexion angle (0 hanging, 90 straight)
                "knee_torque_nm": abs(torque_knee),
                "shear_force_n": shear_n,
                "compression_force_n": compression_n,
                "gravity_scale": self.g_scale,
                "exercise": "Leg Extension"
            })
            
        return pd.DataFrame(results)

    def simulate_squat(self, max_depth_deg=60.0, speed_deg_sec=30.0, duration_sec=6.0, hz=50):
        """
        Simulates a squat: hip and knee flex simultaneously, and then extend back.
        Weight-bearing exercise.
        Ground Reaction Force (GRF) is modeled:
        - GRF_y = (BodyWeight * g_eff) / 2  (Single leg share of weight-bearing)
        - Dynamic vertical acceleration of COM affects GRF: GRF_y = m * (g_eff + a_com) / 2
        """
        dt = 1.0 / hz
        timesteps = int(duration_sec * hz)
        time = np.linspace(0, duration_sec, timesteps)
        
        results = []
        
        # Max flexion in radians
        max_flex_rad = np.radians(max_depth_deg)
        
        for t in time:
            # Sinusoidal flexion angle
            # Flexes from 0 deg (standing straight) to max_depth_deg, and returns
            flex_angle = (max_flex_rad / 2.0) * (1.0 - np.cos(2 * np.pi * t / duration_sec))
            
            # Thigh flexes forward, Knee flexes backward
            theta_thigh = -flex_angle  # thigh angle relative to vertical
            theta_shin = flex_angle    # shin angle relative to vertical
            
            # Kinematics
            hip_x = 0.0
            hip_y = 0.0  # reference frame moving down
            
            # Joint locations (simplified squat posture)
            # Thigh goes down and back
            knee_x = self.L1 * np.sin(theta_thigh)
            knee_y = -self.L1 * np.cos(theta_thigh)
            
            # Shin goes down and forward to keep ankle roughly under hip
            ankle_x = knee_x + self.L2 * np.sin(theta_shin)
            ankle_y = knee_y - self.L2 * np.cos(theta_shin)
            
            # Calculate Ground Reaction Force (per leg)
            # Vertical COM movement (approximate)
            com_y = (self.m1 * (knee_y / 2.0) + self.m2 * (knee_y + ankle_y)/2.0) / (self.m1 + self.m2)
            # Double derivative of com_y (approximated numerically or sinusoidally)
            # For simplicity, vertical GRF is modeled with a dynamic correction based on deceleration at the bottom
            accel_factor = 1.0 + 0.1 * np.cos(2 * np.pi * t / duration_sec) # acceleration increases load at bottom
            
            grf_y = (self.weight * self.g / 2.0) * accel_factor
            
            # Knee torque: Moment arm is horizontal distance from knee joint to ankle joint (where GRF is applied)
            # x_arm = abs(knee_x - ankle_x)
            moment_arm = abs(self.L2 * np.sin(theta_shin))
            torque_knee = grf_y * moment_arm
            
            # Compression and Shear forces at knee joint during weight bearing
            # Compression force is parallel to the shin (vertical force component project onto tibia)
            # Shear force is perpendicular to shin
            # Shin angle relative to vertical is theta_shin
            compression_n = grf_y * np.cos(theta_shin)
            shear_n = grf_y * np.sin(theta_shin)
            
            results.append({
                "time": t,
                "hip_x": hip_x, "hip_y": hip_y,
                "knee_x": knee_x, "knee_y": knee_y,
                "ankle_x": ankle_x, "ankle_y": ankle_y,
                "knee_angle_deg": np.degrees(flex_angle), # Flexion angle
                "knee_torque_nm": torque_knee,
                "shear_force_n": shear_n,
                "compression_force_n": compression_n,
                "gravity_scale": self.g_scale,
                "exercise": "Squat"
            })
            
        return pd.DataFrame(results)

if __name__ == "__main__":
    # Test execution
    print("Testing physics engine...")
    engine = RehabPhysicsEngine(weight_kg=70, gravity_scale=1.0)
    df_ext = engine.simulate_leg_extension(max_rom_deg=90)
    df_squat = engine.simulate_squat(max_depth_deg=60)
    print("Leg Extension Sample:")
    print(df_ext.head(2))
    print("\nSquat Sample:")
    print(df_squat.head(2))
    print("Physics Engine test completed successfully!")
