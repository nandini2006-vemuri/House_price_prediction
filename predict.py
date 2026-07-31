import pickle
import pandas as pd

# Load model
with open("house_price_model.pkl", "rb") as file:
    model = pickle.load(file)

# Get user input
area = int(input("Enter area: "))
bedrooms = int(input("Enter bedrooms: "))
bathrooms = int(input("Enter bathrooms: "))
stories = int(input("Enter stories: "))
parking = int(input("Enter parking: "))

airconditioning = input("Air conditioning (yes/no): ")
prefarea = input("Preferred area (yes/no): ")

# Create input data
house = pd.DataFrame({
    "area": [area],
    "bedrooms": [bedrooms],
    "bathrooms": [bathrooms],
    "stories": [stories],
    "parking": [parking],
    "mainroad_yes": [True],
    "guestroom_yes": [False],
    "basement_yes": [False],
    "hotwaterheating_yes": [False],
    "airconditioning_yes": [airconditioning == "yes"],
    "prefarea_yes": [prefarea == "yes"],
    "furnishingstatus_semi-furnished": [False],
    "furnishingstatus_unfurnished": [False]
})

# Predict
prediction = model.predict(house)

print("Predicted House Price:", round(prediction[0]))
