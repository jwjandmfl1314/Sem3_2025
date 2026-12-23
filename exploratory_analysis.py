import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("preprocessed_moisture.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

print("Dataset shape:", df.shape)
print("\nDescriptive statistics:")
print(df[["raw_value", "normalized_value"]].describe())

print("\nState counts:")
print(df["state"].value_counts())

plt.figure(figsize=(12, 5))
plt.plot(df["timestamp"], df["normalized_value"], marker="o", markersize=3, linewidth=1.5)
plt.xlabel("Timestamp")
plt.ylabel("Normalized Soil Moisture Value")
plt.title("Soil Moisture Time Series")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("moisture_timeseries.png", dpi=150)
plt.show()

plt.figure(figsize=(6, 4))
df["state"].value_counts().plot(kind="bar")
plt.xlabel("State")
plt.ylabel("Count")
plt.title("Dry and Wet State Distribution")
plt.tight_layout()
plt.savefig("state_distribution.png", dpi=150)
plt.show()
