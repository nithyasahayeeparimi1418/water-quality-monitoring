
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Water Quality Dashboard",
    page_icon="💧",
    layout="wide"
)

st.title("💧 Water Quality Monitoring Dashboard")
st.write("Analyze water quality and predict water potability.")

if not os.path.exists("knn_model.pkl") or not os.path.exists("logistic_model.pkl"):
    st.error("Model files are missing. Please upload both trained model files.")
    st.stop()

knn = joblib.load("knn_model.pkl")
lr = joblib.load("logistic_model.pkl")

st.header("Water Quality Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    ph = st.number_input("pH", value=7.0)
    hardness = st.number_input("Hardness", value=200.0)
    solids = st.number_input("Solids", value=20000.0)

with col2:
    chloramines = st.number_input("Chloramines", value=7.0)
    sulfate = st.number_input("Sulfate", value=333.0)
    conductivity = st.number_input("Conductivity", value=400.0)

with col3:
    organic_carbon = st.number_input("Organic Carbon", value=14.0)
    trihalomethanes = st.number_input("Trihalomethanes", value=66.0)
    turbidity = st.number_input("Turbidity", value=4.0)

model_choice = st.selectbox(
    "Choose Machine Learning Model",
    ["KNN", "Logistic Regression"]
)

if st.button("Predict Water Quality"):

    input_data = pd.DataFrame([[
        ph, hardness, solids, chloramines, sulfate,
        conductivity, organic_carbon, trihalomethanes, turbidity
    ]], columns=[
        "ph", "Hardness", "Solids", "Chloramines",
        "Sulfate", "Conductivity", "Organic_carbon",
        "Trihalomethanes", "Turbidity"
    ])

    if model_choice == "KNN":
        prediction = knn.predict(input_data)[0]
        probability = knn.predict_proba(input_data)[0]
    else:
        prediction = lr.predict(input_data)[0]
        probability = lr.predict_proba(input_data)[0]

    if prediction == 1:
        st.success("Prediction: Potable (Safe)")
    else:
        st.error("Prediction: Not Potable (Unsafe)")

    st.write("Prediction confidence for each class:")
    st.write("Unsafe:", round(probability[0] * 100, 2), "%")
    st.write("Safe:", round(probability[1] * 100, 2), "%")

    st.warning(
        "This is an educational machine-learning prediction. "
        "It does not replace laboratory water-quality testing."
    )

st.divider()

st.header("Dataset Visualization")

if os.path.exists("water_potability.csv"):

    df = pd.read_csv("water_potability.csv")

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(df))
    c2.metric("Safe Samples", int((df["Potability"] == 1).sum()))
    c3.metric("Unsafe Samples", int((df["Potability"] == 0).sum()))

    st.subheader("Safe and Unsafe Water Distribution")

    counts = df["Potability"].value_counts().rename(
        index={0: "Unsafe", 1: "Safe"}
    )
    st.bar_chart(counts)

    st.subheader("Water Quality Measurements")

    feature = st.selectbox(
        "Choose a measurement",
        ["ph", "Hardness", "Solids", "Chloramines",
         "Sulfate", "Conductivity", "Organic_carbon",
         "Trihalomethanes", "Turbidity"]
    )

    st.bar_chart(df.groupby("Potability")[feature].mean())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10))

else:
    st.info("Upload water_potability.csv to the app repository to enable dataset visualizations.")
