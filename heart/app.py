import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# -------------------------------
# LOAD MODEL & SCALER
# -------------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# -------------------------------
# FEATURE NAMES
# -------------------------------
feature_names = [
    "age","sex","cp","trestbps","chol","fbs",
    "restecg","thalach","exang","oldpeak",
    "slope","ca","thal"
]

# -------------------------------
# SIDEBAR
# -------------------------------
page = st.sidebar.selectbox(
    "Select Page",
    ["Single Prediction", "Bulk Prediction"]
)

# -------------------------------
# LABELS
# -------------------------------
labels = {
    0: "No Disease",
    1: "Mild",
    2: "Moderate",
    3: "High",
    4: "Severe"
}

# ===============================
# PAGE 1: SINGLE PREDICTION
# ===============================
if page == "Single Prediction":

    st.title("❤️ Heart Disease Prediction")

    age = st.number_input("Age", 20, 100)
    sex = st.selectbox("Sex (0=Female, 1=Male)", [0,1])
    cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
    trestbps = st.number_input("Resting Blood Pressure", 80, 200)
    chol = st.number_input("Cholesterol", 100, 600)
    fbs = st.selectbox("Fasting Blood Sugar (0/1)", [0,1])
    restecg = st.selectbox("Rest ECG (0-2)", [0,1,2])
    thalach = st.number_input("Max Heart Rate", 60, 220)
    exang = st.selectbox("Exercise Angina (0/1)", [0,1])
    oldpeak = st.number_input("ST Depression", 0.0, 6.0)
    slope = st.selectbox("Slope (0-2)", [0,1,2])
    ca = st.selectbox("Major Vessels (0-4)", [0,1,2,3,4])
    thal = st.selectbox("Thalassemia (1-3)", [1,2,3])

    if st.button("Predict"):

        # Input array
        input_data = np.array([[age,sex,cp,trestbps,chol,fbs,
                                restecg,thalach,exang,oldpeak,
                                slope,ca,thal]])

        # Scale
        scaled = scaler.transform(input_data)

        # Convert to DataFrame (important for SHAP labels)
        input_df = pd.DataFrame(scaled, columns=feature_names)

        # Predict
        prediction = model.predict(scaled)[0]
        st.success(f"Prediction: {labels[prediction]}")

        # -------------------------------
        # SHAP EXPLANATION
        # -------------------------------
        st.subheader("Top Feature Contributions")

        try:
            explainer = shap.Explainer(model)
            shap_values = explainer(input_df)

            # Waterfall Plot
            fig, ax = plt.subplots()
            shap.plots.waterfall(shap_values[0], max_display=5, show=False)
            st.pyplot(fig)

        except Exception as e:
            st.error("SHAP Error")
            st.write(e)

        # -------------------------------
        # GLOBAL FEATURE IMPORTANCE
        # -------------------------------
        st.subheader("Global Feature Importance")

        try:
            shap_values_global = explainer(input_df)

            fig2, ax2 = plt.subplots()
            shap.plots.bar(shap_values_global, max_display=10, show=False)
            st.pyplot(fig2)

        except Exception as e:
            st.write("Global SHAP Error:", e)

# ===============================
# PAGE 2: BULK PREDICTION
# ===============================
elif page == "Bulk Prediction":

    st.title("📊 Bulk Prediction")

    file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

    if file is not None:

        # Read file
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)

        st.write("Uploaded Data")
        st.dataframe(df.head())

        try:
            # Remove target if exists
            if "target" in df.columns:
                df = df.drop("target", axis=1)

            # Reorder columns
            df = df[feature_names]

            # Scale
            scaled = scaler.transform(df)

            # Predict
            preds = model.predict(scaled)

            df["Prediction"] = [labels[p] for p in preds]

            st.write("Predicted Data")
            st.dataframe(df)

            # Download button
            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions",
                csv,
                "predictions.csv",
                "text/csv"
            )

        except Exception as e:
            st.error("Error in processing file")
            st.write(e)