# ActiveRecover AI: Smart Rehabilitation & Recovery Planner

ActiveRecover AI is an interactive, physics-driven and machine-learning-assisted physical rehabilitation modeling dashboard. It simulates human lower-limb kinematics (seated leg extensions and squats) under reduced-gravity environments ($0.1g - 1.0g$) to assist physical therapists and researchers in designing progressive, patient-specific loading schedules.

The platform utilizes an **inverse dynamics biomechanical physics solver** to compute joint loads (torque, compression, and shear forces) and a **multi-task PyTorch neural network** to predict recovery timelines, flag safety risks, and calculate weight-bearing readiness.

---

## 🚀 Key Features
1. **Kinematics Physics Engine**: Simulates leg extensions and squat exercises, generating time-series joint load profiles.
2. **Multi-Task Neural Network**: Predicts session safety classification (Low, Medium, High risk), weight-bearing readiness probability (0-100%), and remaining recovery days (MAE: 5.3 days) in a single inference sweep.
3. **AI Recovery Planner**: Sweeps parameters to construct a 6-week progressive loading schedule tailored to the patient's specific injury limits.
4. **HTML/Markdown Report Builder**: Generates and downloads structured clinical sessions reports.
5. **Interactive UI**: Clean, high-contrast, medical pastel-themed Streamlit dashboard with frame-by-frame joint posture visualizers.

---

## 🛠️ Tech Stack
* **Core Language**: Python (3.8+)
* **Machine Learning**: PyTorch, Scikit-Learn
* **Biomechanical Modeling**: NumPy, Pandas, Matplotlib (posture vector visualizer)
* **Frontend Web App**: Streamlit, Plotly (dynamic charts and indicators)

---

## 📦 Project Directory Structure
```
rehab_simulator/
├── requirements.txt      # Dependency configurations
├── patient_profile.py   # Patient intake variables and safety limits
├── physics_engine.py    # Inverse dynamics joint load solver
├── dataset_generator.py # Synthetic data simulation tool
├── model.py             # PyTorch multi-task model architecture
├── train.py             # Data scaling, training & weights saving
├── ai_coach.py          # Progressive schedule algorithm & report builder
├── app.py               # Streamlit web app portal
└── README.md            # Documentation readme
```

---

## 🔧 Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/rehab_simulator.git
   cd rehab_simulator
   ```

2. **Set Up a Virtual Environment**:
   ```bash
   python -m venv myenv
   myenv\Scripts\activate      # On Windows
   source myenv/bin/activate    # On macOS/Linux
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the Neural Network Model**:
   Generate synthetic datasets and train the multi-task model:
   ```bash
   python dataset_generator.py
   python train.py
   ```
   *This exports the trained weights as `rehab_model.pth` and scaling configurations as `rehab_meta.pkl`.*

5. **Run the Dashboard**:
   Launch the Streamlit app locally:
   ```bash
   streamlit run app.py
   ```
   The app will open automatically in your browser at `http://localhost:8501`.

---

## 📊 Model Performance Metrics
* **Risk Level Accuracy**: **94.8%**
* **Weight-Bearing Readiness Accuracy**: **97.0%**
* **Recovery Timeline Prediction MAE**: **5.3 days**

---

## 📜 Disclaimer
This software is intended as an educational simulation tool for biomechanics research and assistant decision-making. It does not constitute medical advice and should not replace clinical diagnosis or supervision by a licensed physical therapist.
