import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("preprocessed_moisture.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

df["time_index"] = np.arange(len(df))

window_size = 5
features = []
targets = []

for i in range(window_size, len(df)):
    features.append(df["normalized_value"].iloc[i - window_size:i].values)
    targets.append(df["normalized_value"].iloc[i])

X = np.array(features)
y = np.array(targets)

split_index = int(len(X) * 0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Linear Regression Results")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

plt.figure(figsize=(12, 5))
plt.plot(y_test, label="Actual", marker="o", markersize=3)
plt.plot(y_pred, label="Predicted", marker="o", markersize=3)
plt.xlabel("Test Sample")
plt.ylabel("Normalized Value")
plt.title("Linear Regression Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("linear_regression_prediction.png", dpi=150)
plt.show()
