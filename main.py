import pandas as pd
data = pd.read_csv(r"C:\Users\Nandini vemuri\Downloads\archive (5)\Housing.csv")
print(data.head())
print(data.info())
data = pd.get_dummies(data, drop_first=True)
print(data.head())
X = data.drop("price", axis=1)
y = data["price"]

print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LinearRegression

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("Model trained successfully!")
print(X_train.shape)
print(X_test.shape)

from sklearn.metrics import r2_score, mean_absolute_error

# Make predictions
y_pred = model.predict(X_test)

# Check accuracy
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("R2 Score:", r2)
print("Mean Absolute Error:", mae)

sample_house = X_test.iloc[0:1]

prediction = model.predict(sample_house)

print("Predicted Price:", prediction[0])
print("Actual Price:", y_test.iloc[0])


from sklearn.ensemble import RandomForestRegressor

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Predict
rf_pred = rf_model.predict(X_test)

# Evaluate
rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)

print("Random Forest R2 Score:", rf_r2)
print("Random Forest MAE:", rf_mae)


import pickle

# Save model
with open("house_price_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")