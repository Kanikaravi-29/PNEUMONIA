import streamlit as st
import pandas as pd
import joblib

# ==========================
# LOAD MODEL
# ==========================

model = joblib.load("pneumonia_model.pkl")

# ==========================
# PAGE
# ==========================

st.set_page_config(
    page_title="Pneumonia Prediction System",
    page_icon="🫁"
)

st.title("🫁 Pneumonia Prediction Dashboard")

st.write(
    "Clinical + SpO₂ based Pneumonia Prediction"
)

# ==========================
# INPUTS
# ==========================

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.slider(
    "Age",
    1,
    100,
    5
)

cough = st.selectbox(
    "Cough",
    ["No", "Yes"]
)

fever = st.selectbox(
    "Fever",
    ["No", "Yes"]
)

breath = st.selectbox(
    "Shortness of Breath",
    ["Mild", "Moderate", "Severe"]
)

spo2 = st.slider(
    "Oxygen Saturation (%)",
    70,
    100,
    95
)

# ==========================
# PREDICT
# ==========================

if st.button("Predict"):

    gender_val = 1 if gender == "Male" else 0
    cough_val = 1 if cough == "Yes" else 0
    fever_val = 1 if fever == "Yes" else 0

    breath_map = {
        "Mild": 1,
        "Moderate": 2,
        "Severe": 3
    }

    breath_val = breath_map[breath]

    X = pd.DataFrame([[
        gender_val,
        age,
        cough_val,
        fever_val,
        breath_val,
        spo2
    ]],
    columns=[
        "Gender",
        "Age",
        "Cough",
        "Fever",
        "Shortness_of_breath",
        "Oxygen_saturation"
    ])

    probability = model.predict_proba(X)[0][1]

    prediction = model.predict(X)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠ Pneumonia Detected")
    else:
        st.success("✅ No Pneumonia")

    st.metric(
        "Pneumonia Probability",
        f"{probability*100:.2f}%"
    )

    st.write("Model Confidence Analysis")

    st.progress(float(probability))