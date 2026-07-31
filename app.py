import streamlit as st
import pickle
import pandas as pd

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Load trained model
model = pickle.load(open("house_price_model.pkl", "rb"))

st.title("🏠 House Price Prediction")
st.write("This app predicts the price of a house using Machine Learning.")

area = st.number_input("Area", min_value=500, max_value=20000)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10)
stories = st.number_input("Stories", min_value=1, max_value=5)
parking = st.number_input("Parking", min_value=0, max_value=5)

airconditioning = st.selectbox(
    "Air Conditioning",
    ["yes", "no"]
)

prefarea = st.selectbox(
    "Preferred Area",
    ["yes", "no"]
)

if st.button("Predict Price"):

    input_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "stories": [stories],
        "parking": [parking],
        "mainroad_yes": [False],
        "guestroom_yes": [False],
        "basement_yes": [False],
        "hotwaterheating_yes": [False],
        "airconditioning_yes": [airconditioning == "yes"],
        "prefarea_yes": [prefarea == "yes"],
        "furnishingstatus_semi-furnished": [False],
        "furnishingstatus_unfurnished": [False]
    })

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ₹ {int(prediction[0]):,}")