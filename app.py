import streamlit as st
import numpy as np
import pandas as pd
import pickle

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# Load Trained Model
# -----------------------------
@st.cache_resource
def load_model():
    with open("diabetes_model.pkl", "rb") as file:
        return pickle.load(file)

try:
    loaded_model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# -----------------------------
# Prediction Function
# -----------------------------
def predict_diabetes(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree,
    age
):

    input_data = pd.DataFrame([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]], columns=[
        'Pregnancies',
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI',
        'DiabetesPedigreeFunction',
        'Age'
    ])

    # Replace medically invalid zero values
    columns_to_clean = [
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI'
    ]

    input_data[columns_to_clean] = input_data[
        columns_to_clean
    ].replace(0, np.nan)

    # Model prediction
    prediction = loaded_model.predict(input_data)[0]

    probabilities = loaded_model.predict_proba(input_data)[0]

    if prediction == 1:
        result = "Model prediction: Diabetes-positive class"
    else:
        result = "Model prediction: Diabetes-negative class"

    confidence = float(probabilities[prediction]) * 100

    return result, confidence


# -----------------------------
# Application Interface
# -----------------------------
st.title("🩺 Diabetes Prediction System")

st.markdown(
    "Enter patient medical information to generate "
    "a machine learning prediction."
)

st.divider()

st.subheader("Patient Information")

# -----------------------------
# Input Form
# -----------------------------
with st.form("diabetes_form"):

    # First row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        pregnancies = st.number_input(
            "Pregnancies", value=1, min_value=0, step=1
        )

    with col2:
        glucose = st.number_input(
            "Glucose", value=120, min_value=0, step=1
        )

    with col3:
        blood_pressure = st.number_input(
            "Blood Pressure", value=70, min_value=0, step=1
        )

    with col4:
        skin_thickness = st.number_input(
            "Skin Thickness", value=20, min_value=0, step=1
        )

    # Second row
    col5, col6, col7, col8 = st.columns(4)

    with col5:
        insulin = st.number_input(
            "Insulin", value=80, min_value=0, step=1
        )

    with col6:
        bmi = st.number_input(
            "BMI", value=25.0, min_value=0.0, step=0.1
        )

    with col7:
        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            value=0.5,
            min_value=0.0,
            step=0.01
        )

    with col8:
        age = st.number_input(
            "Age", value=30, min_value=1, step=1
        )

    submitted = st.form_submit_button(
        "Predict",
        type="primary",
        use_container_width=True
    )

# -----------------------------
# Display Prediction
# -----------------------------
if submitted:

    try:
        result, confidence = predict_diabetes(
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        )

        st.divider()
        st.subheader("Prediction Result")

        if "positive" in result:
            st.error(result)
        else:
            st.success(result)

        st.metric(
            label="Model Probability for Predicted Class",
            value=f"{confidence:.2f}%"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# -----------------------------
# Disclaimer
# -----------------------------
st.divider()

st.markdown(
    "**Disclaimer:** This is an educational research application, "
    "not a clinically validated diagnostic tool."
)

