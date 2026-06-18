import numpy as np
import pandas as pd
import datetime
import random
import os
from patient_profile import PatientProfile
from physics_engine import RehabPhysicsEngine

def generate_rehab_dataset(num_records=2500, filename="rehab_sessions.csv"):
    random.seed(42)
    np.random.seed(42)
    
    injury_types = ["ACL Tear", "Meniscus Tear", "Knee Replacement", "Stroke Rehab"]
    exercises = ["Leg Extension", "Squat"]
    
    data = []
    
    for i in range(num_records):
        # 1. Random patient profile parameters
        name = f"Patient_{i}"
        age = random.randint(18, 75)
        weight_kg = float(np.round(random.uniform(50.0, 110.0), 1))
        injury_type = random.choice(injury_types)
        
        # Days since surgery
        days_since_surgery = random.randint(5, 180)
        surgery_date = datetime.date.today() - datetime.timedelta(days=days_since_surgery)
        
        # ROM limits based on injury and post-op time
        # Standard ROM is 120-140 deg. Right after surgery it's low.
        weeks_post_op = days_since_surgery / 7.0
        max_possible_rom = min(130.0, 30.0 + weeks_post_op * 8.0)
        rom_limit_deg = float(np.round(random.uniform(max_possible_rom - 15, max_possible_rom), 1))
        rom_limit_deg = max(30.0, min(130.0, rom_limit_deg))
        
        profile = PatientProfile(
            name=name,
            age=age,
            weight_kg=weight_kg,
            injury_type=injury_type,
            surgery_date=surgery_date,
            rom_limit_deg=rom_limit_deg,
            therapy_goal="Recovery"
        )
        
        # 2. Session parameters
        gravity_scale = float(np.round(random.uniform(0.1, 1.0), 2))
        exercise = random.choice(exercises)
        
        # Exercise range of motion (cannot exceed patient ROM limit)
        session_rom = float(np.round(random.uniform(20.0, rom_limit_deg), 1))
        
        # 3. Physics Simulation
        engine = RehabPhysicsEngine(weight_kg=weight_kg, gravity_scale=gravity_scale)
        
        if exercise == "Leg Extension":
            df_sim = engine.simulate_leg_extension(max_rom_deg=session_rom, duration_sec=4.0, hz=20)
        else: # Squat
            # Squats flex the knee, standard squat depth max is 90 deg
            squat_depth = min(90.0, session_rom)
            df_sim = engine.simulate_squat(max_depth_deg=squat_depth, duration_sec=6.0, hz=20)
            
        # Get peak values from the physics simulation
        peak_torque = float(df_sim["knee_torque_nm"].max())
        peak_shear = float(df_sim["shear_force_n"].max())
        peak_compression = float(df_sim["compression_force_n"].max())
        
        # 4. Label Generation (ML Targets)
        # Fetch patient-specific safety thresholds
        thresholds = profile.get_safety_thresholds()
        max_torque_th = thresholds["max_torque_nm"]
        max_force_th = thresholds["max_force_n"]
        min_gravity_th = thresholds["min_gravity"]
        
        # Flag rules
        # Exceeds either torque limit or force limit?
        torque_ratio = peak_torque / max_torque_th
        force_ratio = max(peak_shear, peak_compression) / max_force_th
        max_ratio = max(torque_ratio, force_ratio)
        
        # Risk classification: 0=Low, 1=Medium, 2=High
        if max_ratio > 1.05 or gravity_scale < min_gravity_th - 0.1:
            risk_level = 2  # High Risk (unsafe load or violating gravity guidelines too early)
        elif max_ratio > 0.85:
            risk_level = 1  # Medium Risk (borderline load)
        else:
            risk_level = 0  # Low Risk (safe load)
            
        # Full Weight-Bearing Readiness (binary: 0=Not Ready, 1=Ready)
        # Patient is ready for full weight bearing (1.0g) if:
        # - They are at least 6 weeks post-surgery
        # - Under 1.0g simulation, their joint stresses are within limits (risk_level at 1.0g is Low/Medium)
        # Let's run a test 1.0g simulation for this patient to determine readiness
        engine_1g = RehabPhysicsEngine(weight_kg=weight_kg, gravity_scale=1.0)
        if exercise == "Leg Extension":
            df_1g = engine_1g.simulate_leg_extension(max_rom_deg=session_rom, duration_sec=4.0, hz=20)
        else:
            df_1g = engine_1g.simulate_squat(max_depth_deg=min(90.0, session_rom), duration_sec=6.0, hz=20)
        
        peak_torque_1g = df_1g["knee_torque_nm"].max()
        peak_force_1g = max(df_1g["shear_force_n"].max(), df_1g["compression_force_n"].max())
        
        is_ready_1g = int(
            weeks_post_op >= 6.0 and 
            peak_torque_1g <= max_torque_th and 
            peak_force_1g <= max_force_th
        )
        
        # Recovery Milestone: Estimated days to full recovery (e.g., return to daily activities/sports)
        # Base days by injury: ACL = 180, Meniscus = 90, Knee Replacement = 120, Stroke = 240
        base_recovery_days = {
            "ACL Tear": 180,
            "Meniscus Tear": 90,
            "Knee Replacement": 120,
            "Stroke Rehab": 240
        }[injury_type]
        
        # Adjust based on patient age, weight, current ROM progress, and time elapsed
        age_penalty = max(1.0, 1.0 + (age - 30) * 0.008) # older = slower recovery
        weight_penalty = max(1.0, 1.0 + (weight_kg - 70) * 0.004) # heavier = more joint stress, slower recovery
        rom_bonus = max(0.7, 1.2 - (rom_limit_deg / 130.0)) # higher ROM = closer to recovery
        
        # Remaining recovery days
        remaining_recovery_days = base_recovery_days * age_penalty * weight_penalty * rom_bonus - days_since_surgery
        remaining_recovery_days = max(5.0, np.round(remaining_recovery_days, 1))
        
        data.append({
            "age": age,
            "weight_kg": weight_kg,
            "injury_type": injury_type,
            "days_since_surgery": days_since_surgery,
            "rom_limit_deg": rom_limit_deg,
            "gravity_scale": gravity_scale,
            "exercise": exercise,
            "session_rom_deg": session_rom,
            "peak_torque_nm": np.round(peak_torque, 2),
            "peak_shear_n": np.round(peak_shear, 2),
            "peak_compression_n": np.round(peak_compression, 2),
            "max_torque_threshold": np.round(max_torque_th, 2),
            "max_force_threshold": np.round(max_force_th, 2),
            "risk_level": risk_level,
            "weight_bearing_ready": is_ready_1g,
            "days_to_recovery": np.round(remaining_recovery_days, 1)
        })
        
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    print(f"Successfully generated {num_records} rehab session records and saved to {filename}.")
    print("Columns in dataset:", df.columns.tolist())
    print("Risk level counts:\n", df["risk_level"].value_counts())
    print("Weight bearing ready counts:\n", df["weight_bearing_ready"].value_counts())

if __name__ == "__main__":
    generate_rehab_dataset()
