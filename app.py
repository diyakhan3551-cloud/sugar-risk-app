import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Sugar Prediction", page_icon="🩺", layout="centered")
st.title("🩺 Sugar Prediction")
st.write("Enter Patient details check diabetes risk.")


@st.cache_resource
def load_model():
    with open("sugar_model.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose", min_value=40, max_value=250, value=120)
    blood_pressure = st.number_input("Blood Pressure", min_value=30, max_value=130, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=5, max_value=100, value=23)

with col2:
    insulin = st.number_input("Insulin", min_value=10, max_value=900, value=30)
    bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=30.0, format="%.1f")
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.05, max_value=3.0,
                          value=0.5, format="%.3f")
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

if st.button("Predict"):
    # ORDER bilkul wohi jo Colab me X.columns ka tha
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                            insulin, bmi, dpf, age]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.error(f"**High Risk** | Confidence: {probability[1] * 100:.1f}%")
    else:
        st.success(f"**Low Risk** | Confidence: {probability[0] * 100:.1f}%")

st.caption("Ye sirf practice project he, asli medical advice nahi.")
