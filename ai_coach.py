import os
import pickle
import numpy as np
import pandas as pd
import torch
import datetime
from patient_profile import PatientProfile
from physics_engine import RehabPhysicsEngine
from model import RehabRecoveryModel

class RehabCoach:
    def __init__(self, model_path="rehab_model.pth", meta_path="rehab_meta.pkl"):
        self.model_loaded = False
        self.model = None
        self.scaler = None
        self.feature_cols = []
        self.injury_categories = []
        self.exercise_categories = []
        self.num_cols = []
        
        # Load PyTorch model if weights and metadata exist
        if os.path.exists(model_path) and os.path.exists(meta_path):
            try:
                # Load metadata
                with open(meta_path, "rb") as f:
                    meta = pickle.load(f)
                self.scaler = meta["scaler"]
                self.feature_cols = meta["feature_cols"]
                self.injury_categories = meta["injury_categories"]
                self.exercise_categories = meta["exercise_categories"]
                self.num_cols = meta["num_cols"]
                
                # Load model architecture & weights
                self.model = RehabRecoveryModel(input_dim=len(self.feature_cols))
                self.model.load_state_dict(torch.load(model_path))
                self.model.eval()
                self.model_loaded = True
                print("PyTorch model and metadata loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print("Model weights or metadata not found. AI Coach will run in fallback rule-based mode.")

    def predict_session_ml(self, patient_profile, exercise, gravity_scale, session_rom, peak_torque, peak_shear, peak_compression):
        """
        Uses the trained PyTorch model to predict risk level, readiness, and days to recovery.
        Falls back to rule-based logic if the model is not loaded.
        """
        if not self.model_loaded:
            # Fallback rule-based predictions
            thresholds = patient_profile.get_safety_thresholds()
            max_ratio = max(peak_torque / thresholds["max_torque_nm"], max(peak_shear, peak_compression) / thresholds["max_force_n"])
            
            risk_level = 0
            if max_ratio > 1.05:
                risk_level = 2
            elif max_ratio > 0.85:
                risk_level = 1
                
            is_ready = 1 if (patient_profile.days_since_surgery >= 42 and max_ratio < 0.9 and gravity_scale >= 0.9) else 0
            
            # Estimate recovery remaining days
            base_rec = 120
            remaining = max(10, base_rec - patient_profile.days_since_surgery)
            
            return {
                "risk_level": risk_level, # 0, 1, 2
                "readiness_score": float(is_ready * 100.0),
                "predicted_recovery_days": float(remaining)
            }
            
        # Build features input row
        input_data = {}
        # Numeric
        input_data["age"] = patient_profile.age
        input_data["weight_kg"] = patient_profile.weight_kg
        input_data["days_since_surgery"] = patient_profile.days_since_surgery
        input_data["rom_limit_deg"] = patient_profile.rom_limit_deg
        input_data["gravity_scale"] = gravity_scale
        input_data["session_rom_deg"] = session_rom
        input_data["peak_torque_nm"] = peak_torque
        input_data["peak_shear_n"] = peak_shear
        input_data["peak_compression_n"] = peak_compression
        
        # One-hot injury types
        for cat in self.injury_categories:
            input_data[f"injury_{cat}"] = 1.0 if patient_profile.injury_type == cat else 0.0
            
        # One-hot exercises
        for cat in self.exercise_categories:
            input_data[f"exercise_{cat}"] = 1.0 if exercise == cat else 0.0
            
        # Form features array in exact order
        feature_vector = np.array([input_data[col] for col in self.feature_cols]).reshape(1, -1)
        
        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        # Predict
        with torch.no_grad():
            x_tensor = torch.tensor(feature_vector_scaled, dtype=torch.float32)
            risk_logits, readiness_logits, recovery_days = self.model(x_tensor)
            
            # Interpret predictions
            risk_probs = torch.softmax(risk_logits, dim=1).numpy()[0]
            risk_level = int(np.argmax(risk_probs))
            
            readiness_score = float(torch.sigmoid(readiness_logits).numpy()[0][0] * 100.0)
            predicted_recovery_days = float(recovery_days.numpy()[0][0])
            
        return {
            "risk_level": risk_level,
            "readiness_score": max(0.0, min(100.0, readiness_score)),
            "predicted_recovery_days": max(0.0, predicted_recovery_days)
        }

    def generate_gravity_schedule(self, patient_profile, exercise, target_rom):
        """
        Generates a 6-week progressive rehabilitation plan.
        Runs physics simulations at increasing gravity levels and evaluates patient safety.
        """
        schedule = []
        weeks_post_op = patient_profile.days_since_surgery / 7.0
        
        # Base initial gravity based on patient thresholds
        thresholds = patient_profile.get_safety_thresholds()
        initial_gravity = max(0.1, np.round(thresholds["min_gravity"], 1))
        
        # Increment gravity linearly but check boundaries
        gravity_stages = np.linspace(initial_gravity, 1.0, 6)
        
        current_date = datetime.date.today()
        
        for week in range(1, 7):
            g_level = float(np.round(gravity_stages[week-1], 2))
            
            # Simulate physics for this week's exercise
            engine = RehabPhysicsEngine(weight_kg=patient_profile.weight_kg, gravity_scale=g_level)
            
            if exercise == "Leg Extension":
                df_sim = engine.simulate_leg_extension(max_rom_deg=target_rom, duration_sec=4.0, hz=20)
            else:
                df_sim = engine.simulate_squat(max_depth_deg=min(90.0, target_rom), duration_sec=6.0, hz=20)
                
            peak_torque = float(df_sim["knee_torque_nm"].max())
            peak_shear = float(df_sim["shear_force_n"].max())
            peak_compression = float(df_sim["compression_force_n"].max())
            
            # Evaluate using AI/model
            # Temporary profile with advancing weeks
            adjusted_surgery_date = patient_profile.surgery_date  # keep baseline or simulate time skip?
            # To simulate time progression, we temporarily increase the days post surgery in the profile
            simulated_days_since_surgery = patient_profile.days_since_surgery + (week - 1) * 7
            temp_profile = PatientProfile(
                name=patient_profile.name,
                age=patient_profile.age,
                weight_kg=patient_profile.weight_kg,
                injury_type=patient_profile.injury_type,
                surgery_date=current_date - datetime.timedelta(days=simulated_days_since_surgery),
                rom_limit_deg=patient_profile.rom_limit_deg,
                therapy_goal=patient_profile.therapy_goal
            )
            
            ml_pred = self.predict_session_ml(
                temp_profile, exercise, g_level, target_rom, 
                peak_torque, peak_shear, peak_compression
            )
            
            # Decide recommendation action
            risk_labels = {0: "Low (Safe)", 1: "Medium (Caution)", 2: "High (Danger)"}
            risk_status = risk_labels[ml_pred["risk_level"]]
            
            guideline = "Proceed with caution."
            if ml_pred["risk_level"] == 2:
                guideline = "REDUCE gravity. Joint stress exceeds clinical safety limit. Schedule extra resting sessions."
            elif ml_pred["risk_level"] == 1:
                guideline = "Maintain gravity level. Monitor for pain or joint swelling."
            elif ml_pred["risk_level"] == 0:
                guideline = "Approved. Progress to next stage if pain-free."
                
            schedule.append({
                "Week": f"Week {week}",
                "Date": (current_date + datetime.timedelta(weeks=week-1)).strftime("%b %d, %Y"),
                "Gravity": f"{g_level}g",
                "Exercise": exercise,
                "Target ROM": f"{target_rom}°",
                "Peak Torque": f"{peak_torque:.1f} Nm",
                "Peak Force": f"{max(peak_shear, peak_compression):.1f} N",
                "Risk Rating": risk_status,
                "Ready for Weight Bearing": "Yes" if ml_pred["readiness_score"] > 70.0 else "No",
                "Guideline": guideline,
                "RawRisk": ml_pred["risk_level"]
            })
            
        return schedule

    def generate_report_markdown(self, patient_profile, exercise, target_rom, schedule):
        """
        Creates a clean, clinical markdown report summarizing the patient session and recovery schedule.
        """
        weeks_post_op = patient_profile.days_since_surgery / 7.0
        thresholds = patient_profile.get_safety_thresholds()
        
        # Determine current status
        overall_status = "In Progress (Early Stage)"
        if weeks_post_op >= 12.0:
            overall_status = "Late Stage Recovery / Strengthening"
        elif weeks_post_op >= 6.0:
            overall_status = "Mid Stage Recovery / Intermediate Loading"
            
        report_md = f"""# CLINICAL REHABILITATION & RECOVERY REPORT
**System Generated**: {datetime.date.today().strftime('%B %d, %Y')}
**Rehab Simulator Version**: 1.0.0 (AI-Powered)

---

## 1. Patient Clinical Profile
- **Patient Name**: {patient_profile.name}
- **Age**: {patient_profile.age} years old
- **Body Weight**: {patient_profile.weight_kg} kg
- **Primary Diagnosis**: {patient_profile.injury_type}
- **Surgical Timeline**: Post-Op Week {weeks_post_op:.1f} (Surgery Date: {patient_profile.surgery_date.strftime('%B %d, %Y') if patient_profile.surgery_date else 'N/A'})
- **Joint Range of Motion (ROM) Limit**: {patient_profile.rom_limit_deg}°
- **Clinical Phase**: {overall_status}

## 2. Safety Guidelines & Biomechanical Thresholds
- **Max Safe Knee Torque**: {thresholds['max_torque_nm']:.1f} Nm
- **Max Safe Knee Force**: {thresholds['max_force_n']:.1f} N
- **Initial Gravity Guideline**: {thresholds['min_gravity']:.1g}g (Gravity scaling below this level recommended)

## 3. Rehabilitation Simulation Plan
The following 6-week progressive rehabilitation plan was generated by combining biomechanical modeling and multi-task neural network predictions:

| Week | Date | Gravity Scale | Target Exercise | Target ROM | Max Torque | Est. Joint Force | Risk Level | Clinic Guideline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
        for s in schedule:
            report_md += f"| {s['Week']} | {s['Date']} | **{s['Gravity']}** | {s['Exercise']} | {s['Target ROM']} | {s['Peak Torque']} | {s['Peak Force']} | {s['Risk Rating']} | {s['Guideline']} |\n"
            
        report_md += """
---

## 4. Clinician Guidance & Recommendations
- **Dynamic Adjustments**: If the patient experiences pain greater than 3/10 on the Visual Analog Scale (VAS), immediately step down gravity by **0.2g** for the subsequent session.
- **Milestone Validation**: Before advancing to full 1.0g terrestrial exercise, verify patient can perform 3 sets of 15 repetitions at 0.8g with symmetric gait mechanics and no post-exercise effusion.
- **Neuromuscular Coordination**: Focus on terminal extension control during leg extensions and symmetric weight distribution during squats.

*Disclaimer: This report is generated by a biomechanical physics engine and trained neural network. It is designed to assist clinical decision-making and should be reviewed by a licensed therapist before implementation.*
"""
        return report_md
