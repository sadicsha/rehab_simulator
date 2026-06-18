import streamlit as st
import numpy as np
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import os
import pickle

from patient_profile import PatientProfile
from physics_engine import RehabPhysicsEngine
from ai_coach import RehabCoach

# Set page configuration
st.set_page_config(
    page_title="ActiveRecover AI - Smart Rehabilitation Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Premium Dark Theme CSS
st.markdown("""
<style>
    /* Main Background & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #f0f7f4;
        color: #202c25;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header styling */
    h1, h2, h3, h4, h5, h6 {
        color: #15221a;
        font-weight: 600;
        letter-spacing: -0.02em;
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #8fc4aa 0%, #6384b3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .sub-title {
        color: #4a5a51;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #e4ede9 !important;
        border-right: 1px solid #d4e3dc;
    }
    
    section[data-testid="stSidebar"] h2 {
        color: #4ea376;
    }
    
    /* Force form and widget labels, radio options, and selection text to high-contrast dark green/black */
    label, [data-testid="stWidgetLabel"] p, .stWidgetLabel, .stSlider label,
    [data-testid="stRadio"] label, [data-testid="stRadio"] p, div[role="radiogroup"] p {
        color: #202c25 !important;
        font-weight: 600 !important;
    }
    
    /* Card Styles */
    .metric-card {
        background: #ffffff;
        border: 1px solid #d4e3dc;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.03), 0 2px 4px -1px rgba(0, 0, 0, 0.01);
        transition: transform 0.2s, border-color 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #8fc4aa;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #15221a;
        line-height: 1;
        margin-top: 0.5rem;
    }
    
    .metric-label {
        font-size: 0.875rem;
        color: #4a5a51;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Risk Levels styling */
    .risk-low {
        color: #2d7a4d;
        font-weight: bold;
    }
    
    .risk-medium {
        color: #c27a0c;
        font-weight: bold;
    }
    
    .risk-high {
        color: #b33c3c;
        font-weight: bold;
    }
    
    /* Interactive Button hover effects */
    div.stButton > button {
        background: linear-gradient(135deg, #8fc4aa 0%, #6384b3 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    div.stButton > button:hover {
        opacity: 0.9;
        transform: scale(1.02);
        box-shadow: 0 4px 12px rgba(143, 196, 170, 0.4);
    }
    
    /* Custom tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #e4ede9;
        border: 1px solid #d4e3dc;
        border-radius: 8px 8px 0px 0px;
        color: #4a5a51;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #8fc4aa !important;
        color: #202c25 !important;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- INITIALIZE STATE & SERVICES -----------------
# Instantiate AI Coach
coach = RehabCoach()

# Title & Banner
st.markdown("<h1 class='main-title'>ActiveRecover AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Smart Biomechanics & Personalized Recovery Planner</p>", unsafe_allow_html=True)

# ----------------- SIDEBAR: INPUT CONTROLS -----------------
st.sidebar.markdown("## 📋 Patient Intake Form")

patient_name = st.sidebar.text_input("Patient Name", value="Alex Rivera")
patient_age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=32, step=1)
patient_weight = st.sidebar.slider("Body Weight (kg)", 40, 130, 75)
injury_type = st.sidebar.selectbox("Injury/Diagnosis", ["ACL Tear", "Meniscus Tear", "Knee Replacement", "Stroke Rehab"])

# Date Picker for Surgery
surgery_date = st.sidebar.date_input("Surgery Date", value=datetime.date.today() - datetime.timedelta(days=28))
rom_limit_deg = st.sidebar.slider("Joint ROM Limit (Degrees)", 30, 140, 95)
therapy_goal = st.sidebar.text_input("Therapy Goal", value="Return to Running")

# Create Patient Profile instance
patient = PatientProfile(
    name=patient_name,
    age=patient_age,
    weight_kg=patient_weight,
    injury_type=injury_type,
    surgery_date=surgery_date,
    rom_limit_deg=rom_limit_deg,
    therapy_goal=therapy_goal
)

st.sidebar.markdown("## ⚙️ Session Parameters")
exercise = st.sidebar.radio("Therapeutic Exercise", ["Leg Extension", "Squat"])
gravity_scale = st.sidebar.slider("Gravity Level (g)", 0.1, 1.0, 0.4, step=0.05)
session_rom = st.sidebar.slider("Session Target ROM (Degrees)", 15, int(rom_limit_deg), min(45, int(rom_limit_deg)))

# Fetch thresholds
thresholds = patient.get_safety_thresholds()

# ----------------- SIMULATE DATA -----------------
engine = RehabPhysicsEngine(weight_kg=patient_weight, gravity_scale=gravity_scale)
if exercise == "Leg Extension":
    df_sim = engine.simulate_leg_extension(max_rom_deg=session_rom)
else:
    df_sim = engine.simulate_squat(max_depth_deg=min(90.0, session_rom))

# Extract peak values
peak_torque = df_sim["knee_torque_nm"].max()
peak_shear = df_sim["shear_force_n"].max()
peak_compression = df_sim["compression_force_n"].max()
peak_force = max(peak_shear, peak_compression)

# Calculate ratios vs thresholds
torque_ratio = peak_torque / thresholds["max_torque_nm"]
force_ratio = peak_force / thresholds["max_force_n"]

# Get ML predictions
ml_predictions = coach.predict_session_ml(
    patient, exercise, gravity_scale, session_rom, 
    peak_torque, peak_shear, peak_compression
)

# ----------------- TOP METRIC BAR -----------------
st.markdown("### 📊 Live Session Metrics")
col1, col2, col3, col4 = st.columns(4)

with col1:
    safety_status = "SAFE"
    risk_class = "risk-low"
    if ml_predictions["risk_level"] == 2:
        safety_status = "HIGH RISK"
        risk_class = "risk-high"
    elif ml_predictions["risk_level"] == 1:
        safety_status = "CAUTION"
        risk_class = "risk-medium"
        
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Safety Rating</div>
        <div class="metric-value {risk_class}">{safety_status}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Weight-Bearing Readiness</div>
        <div class="metric-value" style="color: #06b6d4;">{ml_predictions['readiness_score']:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Peak Knee Torque</div>
        <div class="metric-value">{peak_torque:.1f} <span style="font-size: 1rem; color: #94a3b8;">Nm</span></div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Peak Joint Force</div>
        <div class="metric-value">{peak_force:.1f} <span style="font-size: 1rem; color: #94a3b8;">N</span></div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ----------------- TABS -----------------
tab1, tab2, tab3 = st.tabs([
    "🎨 Biomechanical Simulation & Trajectory", 
    "🧠 Machine Learning Insights", 
    "📋 Clinical Coach & Recovery Schedule"
])

# ----------------- TAB 1: SIMULATION & SCHEMATIC -----------------
with tab1:
    st.markdown("### 🦵 Live Joint Trajectory & Force Fields")
    
    col_plot, col_controls = st.columns([2, 1])
    
    with col_controls:
        st.markdown("""
        **Physics Model Visualizer**  
        Select a frame in the simulation to visualize the leg structure, force vectors, and angular position.
        """)
        
        # Frame selection slider
        total_frames = len(df_sim)
        frame_idx = st.slider("Select Simulation Frame", 0, total_frames - 1, total_frames // 2)
        
        frame_data = df_sim.iloc[frame_idx]
        
        st.write(f"**Current Frame Time**: {frame_data['time']:.2f} seconds")
        st.write(f"**Current Knee Angle**: {frame_data['knee_angle_deg']:.1f}°")
        st.write(f"**Current Joint Torque**: {frame_data['knee_torque_nm']:.1f} Nm")
        st.write(f"**Current Shear Force**: {frame_data['shear_force_n']:.1f} N")
        st.write(f"**Current Compression**: {frame_data['compression_force_n']:.1f} N")
        
        # Warning signals
        if frame_data["knee_torque_nm"] > thresholds["max_torque_nm"]:
            st.warning(f"⚠️ Torque exceeds safety limit of {thresholds['max_torque_nm']:.1f} Nm!")
        if max(frame_data["shear_force_n"], frame_data["compression_force_n"]) > thresholds["max_force_n"]:
            st.error(f"🚨 Joint force exceeds compression/shear safety limit of {thresholds['max_force_n']:.1f} N!")
            
    with col_plot:
        # Create schematic plot of the leg
        fig, ax = plt.subplots(figsize=(4.0, 3.2), facecolor='#f0f7f4')
        ax.set_facecolor('#ffffff')
        
        hx, hy = frame_data["hip_x"], frame_data["hip_y"]
        kx, ky = frame_data["knee_x"], frame_data["knee_y"]
        ax_pos_x, ax_pos_y = frame_data["ankle_x"], frame_data["ankle_y"]
        
        # Draw Segments
        ax.plot([hx, kx], [hy, ky], 'o-', color='#6384b3', linewidth=3, markersize=6, label="Thigh")
        ax.plot([kx, ax_pos_x], [ky, ax_pos_y], 'o-', color='#d97706', linewidth=3, markersize=6, label="Shin/Foot")
        
        # Draw Joints
        ax.scatter([hx], [hy], color='#c05b82', s=80, zorder=5, label="Hip")
        ax.scatter([kx], [ky], color='#4ea376', s=80, zorder=5, label="Knee")
        
        # Draw Force Vector: Gravity (effective gravity force on shin COM)
        # Shin center of mass is halfway down the shin segment
        com_x = kx + 0.5 * (ax_pos_x - kx)
        com_y = ky + 0.5 * (ax_pos_y - ky)
        
        # Draw gravity vector pointing downwards
        grav_scale_plot = 0.2 * (patient_weight * 9.81 * gravity_scale) / (patient_weight * 9.81)
        ax.arrow(com_x, com_y, 0, -0.12 * gravity_scale, head_width=0.015, head_length=0.02, fc='#c05b82', ec='#c05b82', label="Gravity")
        
        # Plot styling
        ax.set_xlim(-0.2, 0.9)
        ax.set_ylim(-0.8, 0.4)
        ax.grid(True, color='#e1ede6', linestyle='--', alpha=0.8)
        ax.set_aspect('equal')
        ax.tick_params(colors='#4a5a51', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#cbd5e1')
        ax.set_title("Biomechanical Posture & Vector Layout", color='#15221a', fontsize=9, pad=6)
        ax.legend(loc="upper right", facecolor='#ffffff', edgecolor='#e2e8f0', labelcolor='#202c25', fontsize=7)
        
        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)
        
    st.markdown("---")
    st.markdown("#### Biomechanical Time-Series Data")
    
    # Time-series curves using Plotly
    fig_lines = go.Figure()
    fig_lines.add_trace(go.Scatter(x=df_sim["time"], y=df_sim["knee_torque_nm"], name="Knee Torque (Nm)", line=dict(color="#3b82f6", width=2.5)))
    fig_lines.add_trace(go.Scatter(x=df_sim["time"], y=df_sim["shear_force_n"], name="Shear Force (N)", line=dict(color="#ec4899", width=2)))
    fig_lines.add_trace(go.Scatter(x=df_sim["time"], y=df_sim["compression_force_n"], name="Compression Force (N)", line=dict(color="#10b981", width=2)))
    
    fig_lines.update_layout(
        title={
            "text": "Joint Torque and Reaction Force Trajectories over Cycle",
            "font": {"color": "#15221a", "size": 16}
        },
        xaxis={
            "title": "Time (seconds)",
            "title_font": {"color": "#202c25"},
            "tickfont": {"color": "#202c25"}
        },
        yaxis={
            "title": "Load Units",
            "title_font": {"color": "#202c25"},
            "tickfont": {"color": "#202c25"}
        },
        template="plotly_white",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#f0f7f4",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#202c25"}
        },
        margin=dict(l=40, r=40, t=50, b=40)
    )
    
    st.plotly_chart(fig_lines, use_container_width=True)

# ----------------- TAB 2: ML INSIGHTS -----------------
with tab2:
    st.markdown("### 🧠 PyTorch Neural Network Biomechanical Predictions")
    
    col_ml_1, col_ml_2 = st.columns(2)
    
    with col_ml_1:
        st.markdown("#### Clinical Safety Predictions")
        
        # Gauge chart for Weight Bearing Readiness
        fig_ready = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = ml_predictions["readiness_score"],
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "AI Weight-Bearing Readiness", 'font': {'size': 18, 'color': '#15221a'}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#4a5a51"},
                'bar': {'color': "#8fc4aa"},
                'bgcolor': "#e4ede9",
                'borderwidth': 2,
                'bordercolor': "#cbd5e1",
                'steps': [
                    {'range': [0, 50], 'color': '#ffebee'},
                    {'range': [50, 75], 'color': '#fff8e1'},
                    {'range': [75, 100], 'color': '#e8f5e9'}
                ],
                'threshold': {
                    'line': {'color': "#6384b3", 'width': 4},
                    'thickness': 0.75,
                    'value': 75.0
                }
            }
        ))
        fig_ready.update_layout(
            paper_bgcolor="#f0f7f4",
            plot_bgcolor="#f0f7f4",
            font={'color': "#202c25"},
            height=300,
            margin=dict(l=30, r=30, t=50, b=30)
        )
        st.plotly_chart(fig_ready, use_container_width=True)
        
    with col_ml_2:
        st.markdown("#### Recovery Analytics")
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Days to Recovery Milestone Card
        st.markdown(f"""
        <div class="metric-card" style="text-align: center; max-width: 400px; margin: 0 auto; border-color: #3b82f6;">
            <div class="metric-label">Estimated Days to Full Recovery</div>
            <div class="metric-value" style="font-size: 4rem; color: #3b82f6; margin: 1rem 0;">
                {ml_predictions['predicted_recovery_days']:.1f}
            </div>
            <div style="font-size: 0.9rem; color: #94a3b8;">
                Based on age, current ROM limits, surgical timeline, and weight-bearing parameters.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Side-by-Side Validation: Physics vs AI
    st.markdown("#### Biomechanics Verification: Physics Simulation vs Neural Net Inference")
    col_side1, col_side2 = st.columns(2)
    
    with col_side1:
        st.markdown("##### ⚙️ Classical Biomechanical Calculations")
        st.write(f"- **Calculated Peak Torque**: {peak_torque:.1f} Nm")
        st.write(f"- **Calculated Peak Reaction Force**: {peak_force:.1f} N")
        st.write(f"- **Patient Torque Safety Capacity**: {thresholds['max_torque_nm']:.1f} Nm")
        st.write(f"- **Patient Force Safety Capacity**: {thresholds['max_force_n']:.1f} N")
        torque_percent = min(100.0, torque_ratio * 100)
        force_percent = min(100.0, force_ratio * 100)
        
        st.write("Torque Utilization:")
        st.progress(torque_percent / 100.0)
        st.write("Force Utilization:")
        st.progress(force_percent / 100.0)
        
    with col_side2:
        st.markdown("##### 🧠 PyTorch Neural Network Predictions")
        st.write(f"- **Model Loaded**: {'Yes (Active)' if coach.model_loaded else 'No (Running in Fallback Mode)'}")
        st.write(f"- **Predicted Risk Class**: {safety_status} (Class: {ml_predictions['risk_level']})")
        st.write(f"- **Estimated Readiness probability**: {ml_predictions['readiness_score']/100.0:.3f}")
        st.write(f"- **Remaining Recovery Forecast**: {ml_predictions['predicted_recovery_days']:.1f} days")
        
        # Display training loss if available
        if os.path.exists("training_loss.png"):
            st.image("training_loss.png", caption="PyTorch Multi-Task Model Training Curve")

# ----------------- TAB 3: COACH & SCHEDULES -----------------
with tab3:
    st.markdown("### 📋 AI Rehabilitation Schedule & Export")
    
    col_co1, col_co2 = st.columns([2, 1])
    
    # Track current input parameters to detect modifications
    current_params = (patient_name, patient_age, patient_weight, injury_type, exercise, session_rom)
    
    with col_co1:
        # Schedule generation button
        if st.button("Generate 6-Week Progressive Rehab Plan"):
            with st.spinner("Analyzing biomechanical forces and predictive milestones..."):
                schedule = coach.generate_gravity_schedule(patient, exercise, session_rom)
                st.session_state["schedule"] = schedule
                st.session_state["report_md"] = coach.generate_report_markdown(patient, exercise, session_rom, schedule)
                st.session_state["generated_for"] = current_params
                st.success("Plan Generated Successfully!")
                
    with col_co2:
        if os.path.exists("rehab_therapy.png"):
            st.image("rehab_therapy.png", caption="Anti-Gravity Therapy Simulator", use_container_width=True)
            
    # Display schedule if it exists in state
    if "schedule" in st.session_state:
        # Show a warning if inputs have changed since generation
        if st.session_state.get("generated_for") != current_params:
            st.warning("⚠️ Parameter inputs have changed! Please click the 'Generate 6-Week Progressive Rehab Plan' button above to refresh the schedule and report for the new patient.")
        df_sched = pd.DataFrame(st.session_state["schedule"])
        
        # Display schedule table
        # We can format the DataFrame nicely
        formatted_df = df_sched.copy()
        # Drop raw columns
        formatted_df = formatted_df.drop(columns=["RawRisk"])
        
        st.dataframe(
            formatted_df,
            column_config={
                "Week": st.column_config.TextColumn("Rehab Week", width="small"),
                "Date": st.column_config.TextColumn("Date", width="medium"),
                "Gravity": st.column_config.TextColumn("Gravity Level", width="small"),
                "Exercise": st.column_config.TextColumn("Exercise", width="small"),
                "Target ROM": st.column_config.TextColumn("Target ROM", width="small"),
                "Peak Torque": st.column_config.TextColumn("Peak Torque", width="small"),
                "Peak Force": st.column_config.TextColumn("Peak Joint Force", width="small"),
                "Risk Rating": st.column_config.TextColumn("Risk level", width="medium"),
                "Ready for Weight Bearing": st.column_config.TextColumn("Weight Bearing Ready", width="small"),
                "Guideline": st.column_config.TextColumn("AI Guideline", width="large"),
            },
            hide_index=True,
            use_container_width=True
        )
        
        st.markdown("---")
        st.markdown("#### Clinical Session Report (Markdown Format)")
        
        # Download report
        st.download_button(
            label="Download Session Report (.md)",
            data=st.session_state["report_md"],
            file_name=f"Rehab_Report_{patient_name.replace(' ', '_')}.md",
            mime="text/markdown"
        )
        
        st.markdown("##### Report Preview")
        with st.container(height=400, border=True):
            st.markdown(st.session_state["report_md"])
    else:
        st.info("Click the 'Generate 6-Week Progressive Rehab Plan' button above to generate a recovery schedule.")
