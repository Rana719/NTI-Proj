import streamlit as st
import pickle
import numpy as np
import pandas as pd

# --------------------------
# Load Models
# --------------------------
models = {}
model_names = ["Logistic Regression", "Random Forest", "KNN", "XGBoost"]

for name in model_names:
    filename = f"{name.replace(' ', '_').lower()}_model.pkl"
    with open(filename, "rb") as f:
        models[name] = pickle.load(f)

# --------------------------
# Streamlit UI
# --------------------------
st.title("📊 Placement Prediction App")
st.write("Choose a model and enter student details to predict placement.")

# Select model
selected_model = st.selectbox("Choose Model", model_names)

# Example input fields (you can adjust to your dataset features)
gender = st.selectbox("Gender", ["Male", "Female"])
ssc_p = st.number_input("SSC Percentage", min_value=0.0, max_value=100.0, step=0.1)
hsc_p = st.number_input("HSC Percentage", min_value=0.0, max_value=100.0, step=0.1)
degree_p = st.number_input("Degree Percentage", min_value=0.0, max_value=100.0, step=0.1)
etest_p = st.number_input("Employability Test Percentage", min_value=0.0, max_value=100.0, step=0.1)

# Convert gender to numeric (example: Male=1, Female=0)
gender_num = 1 if gender == "Male" else 0

# Predict button
if st.button("Predict Placement"):
    # Prepare input
    features = np.array([[gender_num, ssc_p, hsc_p, degree_p, etest_p]])
    model = models[selected_model]
    prediction = model.predict(features)[0]

    if prediction == 1:
        st.success("🎉 The student is likely to be Placed!")
    else:
        st.error("❌ The student is likely Not Placed.")


# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Convert user input to DataFrame
input_df = pd.DataFrame([user_data])

# Scale input
input_scaled = scaler.transform(input_df)

# Make prediction
prediction = model.predict(input_scaled)[0]
