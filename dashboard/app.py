"""
app.py — Premium Streamlit Dashboard
Run:
streamlit run dashboard/app.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------
# PATH SETUP
# ---------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

DATA_PATH = os.path.join(ROOT_DIR, "data", "raw", "employee_data.csv")
MODEL_DIR = os.path.join(ROOT_DIR, "models")

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="PerformIQ - HR Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------
# CSS
# ---------------------------------------------------
st.markdown("""
<style>
html, body, [class*="css"] {
    background-color: #0a0e1a;
    color: white;
    font-family: sans-serif;
}

.stApp {
    background-color: #0a0e1a;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

.kpi-card {
    background: #111827;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    border: 1px solid #1f2937;
}

.kpi-value {
    font-size: 34px;
    font-weight: bold;
    color: #38bdf8;
}

.kpi-label {
    color: #94a3b8;
    font-size: 14px;
}

.block {
    background: #111827;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #1f2937;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    else:
        st.error("Dataset not found.")
        return pd.DataFrame()

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------
@st.cache_resource
def load_model():
    try:
        model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        target_le = joblib.load(os.path.join(MODEL_DIR, "target_le.pkl"))
        feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
        return model, scaler, target_le, feature_names
    except:
        return None, None, None, None

df = load_data()
model, scaler, target_le, feature_names = load_model()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
with st.sidebar:
    st.title("⚡ PerformIQ")
    st.caption("AI Powered HR Analytics")

    if not df.empty:
        dept_filter = st.multiselect(
            "Department",
            options=df["department"].unique(),
            default=df["department"].unique()
        )

        perf_filter = st.multiselect(
            "Performance",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"]
        )

# ---------------------------------------------------
# FILTER DATA
# ---------------------------------------------------
if not df.empty:
    filtered_df = df[
        (df["department"].isin(dept_filter)) &
        (df["performance_label"].isin(perf_filter))
    ]
else:
    filtered_df = pd.DataFrame()

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.title("⚡ PerformIQ Dashboard")
st.caption("Employee Performance Intelligence Platform. Because managers love charts more than people.")

tabs = st.tabs([
    "Overview",
    "Analytics",
    "Deep Dive",
    "Predict"
])

# ===================================================
# TAB 1
# ===================================================
with tabs[0]:

    if not filtered_df.empty:
        high = (filtered_df["performance_label"] == "High").sum()
        med = (filtered_df["performance_label"] == "Medium").sum()
        low = (filtered_df["performance_label"] == "Low").sum()
        sat = filtered_df["satisfaction_score"].mean()

        c1, c2, c3, c4 = st.columns(4)

        for col, val, lab in zip(
            [c1, c2, c3, c4],
            [high, med, low, round(sat, 2)],
            ["High", "Medium", "Low", "Avg Satisfaction"]
        ):
            with col:
                st.markdown(f"""
                <div class='kpi-card'>
                    <div class='kpi-value'>{val}</div>
                    <div class='kpi-label'>{lab}</div>
                </div>
                """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            pie = px.pie(
                filtered_df,
                names="performance_label",
                title="Performance Distribution",
                hole=0.5
            )
            st.plotly_chart(pie, use_container_width=True)

        with col2:
            bar = px.histogram(
                filtered_df,
                x="department",
                color="performance_label",
                barmode="group",
                title="Department Performance"
            )
            st.plotly_chart(bar, use_container_width=True)

# ===================================================
# TAB 2
# ===================================================
with tabs[1]:

    if not filtered_df.empty:
        c1, c2 = st.columns(2)

        with c1:
            fig = px.box(
                filtered_df,
                x="performance_label",
                y="salary",
                color="performance_label",
                title="Salary vs Performance"
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.histogram(
                filtered_df,
                x="training_hours",
                color="performance_label",
                title="Training Hours"
            )
            st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(
            filtered_df,
            x="satisfaction_score",
            y="manager_rating",
            size="salary",
            color="performance_label",
            title="Satisfaction vs Manager Rating"
        )
        st.plotly_chart(fig, use_container_width=True)

# ===================================================
# TAB 3
# ===================================================
with tabs[2]:

    if not filtered_df.empty:
        num_cols = filtered_df.select_dtypes(include=np.number).columns
        corr = filtered_df[num_cols].corr()

        heat = px.imshow(
            corr,
            text_auto=True,
            title="Correlation Heatmap"
        )
        st.plotly_chart(heat, use_container_width=True)

# ===================================================
# TAB 4
# ===================================================
with tabs[3]:

    st.subheader("Predict Employee Performance")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.slider("Age", 20, 60, 30)
        years_exp = st.slider("Years Experience", 0, 35, 5)
        salary = st.number_input("Salary", 30000, 200000, 60000)
        training = st.slider("Training Hours", 0, 100, 40)

    with c2:
        attendance = st.slider("Attendance", 0.5, 1.0, 0.9)
        overtime = st.slider("Overtime", 0, 200, 30)
        satisfaction = st.slider("Satisfaction", 1.0, 5.0, 3.5)
        projects = st.slider("Projects", 1, 30, 8)

    with c3:
        peer = st.slider("Peer Review", 1.0, 5.0, 3.5)
        manager = st.slider("Manager Rating", 1.0, 5.0, 3.5)
        gender = st.selectbox("Gender", ["Male", "Female", "Non-Binary"])
        dept = st.selectbox(
            "Department",
            ["Engineering", "Sales", "HR", "Marketing", "Finance", "Operations"]
        )

    if st.button("Predict Performance"):

        if model is None:
            st.error("Model files missing. Run training first.")
        else:
            gender_map = {"Male": 0, "Female": 1, "Non-Binary": 2}
            dept_map = {
                "Engineering": 0,
                "Finance": 1,
                "HR": 2,
                "Marketing": 3,
                "Operations": 4,
                "Sales": 5
            }

            raw = {
                "age": age,
                "gender": gender_map[gender],
                "department": dept_map[dept],
                "years_experience": years_exp,
                "salary": salary,
                "training_hours": training,
                "attendance_rate": attendance,
                "overtime_hours": overtime,
                "satisfaction_score": satisfaction,
                "projects_completed": projects,
                "peer_review_score": peer,
                "manager_rating": manager,
                "salary_per_year_exp": salary / (years_exp + 1),
                "engagement_score": (peer + satisfaction) / 2,
                "productivity_index": projects / (overtime + 1)
            }

            X = pd.DataFrame([raw])
            X = X[feature_names]
            X_scaled = scaler.transform(X)

            pred = model.predict(X_scaled)[0]
            proba = model.predict_proba(X_scaled)[0]

            label = target_le.inverse_transform([pred])[0]
            conf = round(np.max(proba) * 100, 2)

            st.success(f"Prediction: {label}")
            st.info(f"Confidence: {conf}%")

            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=conf,
                title={"text": "Confidence"},
                gauge={"axis": {"range": [0, 100]}}
            ))

            st.plotly_chart(gauge, use_container_width=True)

            if label == "High":
                st.write("• Promotion candidate")
                st.write("• Bonus eligible")
                st.write("• Leadership pipeline")

            elif label == "Medium":
                st.write("• Skill upgradation")
                st.write("• Monthly reviews")
                st.write("• Stretch goals")

            else:
                st.write("• Performance plan")
                st.write("• Close mentoring")
                st.write("• Weekly monitoring")

st.caption("PerformIQ Dashboard ready. Another corporate oracle has been born.")