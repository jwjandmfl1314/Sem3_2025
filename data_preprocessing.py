import pandas as pd
import numpy as np

INPUT_FILE = "moisture_log.csv"
OUTPUT_FILE = "preprocessed_moisture.csv"

df = pd.read_csv(INPUT_FILE)
df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values("timestamp")
df = df.drop_duplicates(subset=["timestamp"])
df = df.dropna(subset=["raw_value", "state"])

df["raw_value"] = pd.to_numeric(df["raw_value"], errors="coerce")
df = df.dropna(subset=["raw_value"])

df["smoothed_value"] = df["raw_value"].rolling(window=3, min_periods=1).mean()

min_value = df["smoothed_value"].min()
max_value = df["smoothed_value"].max()

if max_value == min_value:
    df["normalized_value"] = 0.5
else:
    df["normalized_value"] = (df["smoothed_value"] - min_value) / (max_value - min_value)

df.to_csv(OUTPUT_FILE, index=False)

print("Preprocessing completed.")
print(f"Input records: {len(df)}")
print(f"Output file: {OUTPUT_FILE}")
