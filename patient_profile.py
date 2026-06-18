import datetime

class PatientProfile:
    def __init__(self, name, age, weight_kg, injury_type, surgery_date, rom_limit_deg, therapy_goal):
        self.name = name
        self.age = age
        self.weight_kg = weight_kg
        self.injury_type = injury_type  # "ACL Tear", "Meniscus Tear", "Knee Replacement", "Stroke Rehab"
        self.surgery_date = surgery_date  # datetime.date object
        self.rom_limit_deg = rom_limit_deg  # Range of Motion limit in degrees
        self.therapy_goal = therapy_goal

    @property
    def days_since_surgery(self):
        if not self.surgery_date:
            return 180  # Default to fully healed if no date
        today = datetime.date.today()
        delta = today - self.surgery_date
        return max(0, delta.days)

    def get_safety_thresholds(self):
        """
        Returns a dict of biomechanical safety thresholds:
        - max_torque_nm: Max allowable joint torque (Nm)
        - max_force_n: Max allowable joint force (N)
        - min_gravity: Safe initial gravity scaling level
        """
        # Base limits calculated from body weight under standard gravity (9.81 m/s^2)
        base_force = self.weight_kg * 9.81
        # Torque threshold based on a typical leg segment length (approx 0.5m)
        base_torque = base_force * 0.5  
        
        # Modify based on injury type and time elapsed since surgery
        weeks_post_op = self.days_since_surgery / 7.0
        
        # Progression scaling factor (the longer post-surgery, the higher stress they can handle)
        progression_factor = min(1.0, 0.2 + (weeks_post_op / 12.0)) # Max capacity at 12 weeks
        
        if self.injury_type == "ACL Tear":
            # ACL is highly sensitive to shear force and sudden extension torque
            return {
                "max_torque_nm": base_torque * 0.8 * progression_factor,
                "max_force_n": base_force * 1.2 * progression_factor,
                "min_gravity": 0.2 if weeks_post_op < 4 else 0.5
            }
        elif self.injury_type == "Meniscus Tear":
            # Meniscus is highly sensitive to compression forces
            return {
                "max_torque_nm": base_torque * 1.0 * progression_factor,
                "max_force_n": base_force * 0.8 * progression_factor, # lower compression force
                "min_gravity": 0.3 if weeks_post_op < 4 else 0.6
            }
        elif self.injury_type == "Knee Replacement":
            # Total joint replacement has strict limits on mechanical torque early on
            return {
                "max_torque_nm": base_torque * 0.6 * progression_factor,
                "max_force_n": base_force * 1.0 * progression_factor,
                "min_gravity": 0.1 if weeks_post_op < 3 else 0.4
            }
        elif self.injury_type == "Stroke Rehab":
            # Neurological conditions focus on coordination, joint limits are more general but ROM is key
            return {
                "max_torque_nm": base_torque * 0.9 * progression_factor,
                "max_force_n": base_force * 1.1 * progression_factor,
                "min_gravity": 0.2
            }
        else:
            # Default
            return {
                "max_torque_nm": base_torque * progression_factor,
                "max_force_n": base_force * progression_factor,
                "min_gravity": 0.2
            }

    def to_dict(self):
        return {
            "name": self.name,
            "age": self.age,
            "weight_kg": self.weight_kg,
            "injury_type": self.injury_type,
            "days_since_surgery": self.days_since_surgery,
            "rom_limit_deg": self.rom_limit_deg,
            "therapy_goal": self.therapy_goal
        }
