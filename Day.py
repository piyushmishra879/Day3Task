import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#Q1:
df = pd.read_csv("Housing.csv")
print(df.head())

yes_no_columns = ['mainroad', 'guestroom', 'basement',
                  'hotwaterheating', 'airconditioning',
                  'prefarea']

for col in yes_no_columns:
    df[col] = df[col].map({'yes': 1, 'no': 0})

df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)

print(df.head())

# Q2:

# Define Features and Target
X = df.drop("price", axis=1)
y = df["price"]

# Split Data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print("Training data size:", X_train.shape)
print("Testing data size:", X_test.shape)

# Q3:
model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained successfully!")

# Q4:
y_pred = model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Q5:
#  Plot Area vs Price
plt.scatter(df["area"], df["price"], color='blue')

# Plot regression line using Area only
area_values = df[["area"]]
area_model = LinearRegression()
area_model.fit(area_values, df["price"])

plt.plot(df["area"],
         area_model.predict(area_values),
         color='red')

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price Regression Line")
plt.show()