import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("❤️ HeartSense: Prediction of Cardiovascular Disorders  Prediction")

age = st.number_input("Age", 1, 120, 45)
sex = st.selectbox("Sex (0=Female, 1=Male)", [0, 1])
cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
chol = st.number_input("Cholesterol", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
restecg = st.selectbox("Rest ECG", [0, 1, 2])
thalach = st.number_input("Max Heart Rate", 60, 220, 150)
exang = st.selectbox("Exercise Angina", [0, 1])
oldpeak = st.number_input("ST Depression", 0.0, 6.0, 1.0)
slope = st.selectbox("Slope (0-2)", [0, 1, 2])
ca = st.selectbox("Major Vessels (0-4)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thalassemia (1-3)", [1, 2, 3])

if st.button("Predict"):
    input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs,
                                restecg, thalach, exang, oldpeak,
                                slope, ca, thal]],
                              columns=["age","sex","cp","trestbps","chol",
                                       "fbs","restecg","thalach","exang",
                                       "oldpeak","slope","ca","thal"])
    
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    severity = ["No Disease","Mild","Moderate","High","Severe"]
    st.success(f"Predicted Severity: **{severity[prediction]}**")
