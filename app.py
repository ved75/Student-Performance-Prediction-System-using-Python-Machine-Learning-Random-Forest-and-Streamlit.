"""
Student Performance Prediction System
Run: streamlit run app.py
"""
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_FILE = "student_model.pkl"
FEATURES = [
    "study_hours_per_day",
    "attendance_percent",
    "previous_exam_marks",
    "assignments_completed",
    "sleep_hours",
]

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction System")
st.write(
    "Estimate a student's possible final examination marks using "
    "study habits and academic indicators."
)
st.info(
    "Educational demonstration only. The included training dataset is synthetic; "
    "predictions are not validated for real academic decisions."
)

if not os.path.exists(MODEL_FILE):
    st.warning("Model not found. In the project folder, run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_FILE)

st.subheader("Enter student details")
with st.form("student_details"):
    study = st.slider("Study hours per day", 0.0, 12.0, 4.0, 0.5)
    attendance = st.slider("Attendance (%)", 0, 100, 80)
    previous = st.slider("Previous exam marks", 0, 100, 65)
    assignments = st.slider("Assignments completed (out of 10)", 0, 10, 7)
    sleep = st.slider("Sleep hours per night", 0.0, 12.0, 7.0, 0.5)
    submitted = st.form_submit_button("Predict marks")

if submitted:
    student = pd.DataFrame(
        [[study, attendance, previous, assignments, sleep]],
        columns=FEATURES
    )
    result = float(np.clip(model.predict(student)[0], 0, 100))
    st.success(f"Estimated final marks: {result:.1f} / 100")
    if result >= 75:
        st.write("Performance band: Higher estimate")
    elif result >= 50:
        st.write("Performance band: Moderate estimate")
    else:
        st.write("Performance band: Needs improvement")
    st.caption("This is a model estimate, not a guaranteed examination result.")
