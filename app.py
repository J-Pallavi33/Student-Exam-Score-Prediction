
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Exam Score Prediction",
    page_icon="🎓",
    layout="centered"
)

# Load trained model
model = joblib.load("student_score_model.pkl")

# Website heading
st.title("🎓 Student Exam Score Prediction")

st.write(
    "A Machine Learning project that predicts "
    "student exam scores based on study hours."
)

st.divider()

# Student details
st.subheader("Enter Student Details")

student_name = st.text_input("Student Name")

hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=10.0,
    value=5.0,
    step=0.5
)

# Prediction
if st.button("Predict Exam Score", type="primary"):

    if student_name.strip() == "":
        st.warning("Please enter the student name.")

    else:
        student = pd.DataFrame({
            "Study Hours": [hours]
        })

        prediction = model.predict(student)[0]

        st.success("Prediction Completed!")

        st.subheader("Prediction Result")

        st.write("Student Name:", student_name)
        st.write("Study Hours:", hours)

        st.metric(
            label="Predicted Exam Score",
            value=f"{prediction:.2f} / 100"
        )

st.divider()

# About project
st.subheader("About This Project")

st.write(
    "This project uses Linear Regression to estimate "
    "exam scores based on the number of study hours."
)

st.caption("Developed using Python, Pandas, Scikit-learn and Streamlit.")
