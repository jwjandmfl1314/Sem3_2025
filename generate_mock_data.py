import pandas as pd
from datetime import datetime, timedelta

start_time = datetime(2026, 12, 22, 8, 13)
end_time = datetime(2026, 12, 23, 14, 43)
interval = timedelta(minutes=30)

records = []
current_time = start_time

while current_time <= end_time:
    records.append({
        "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_value": 0,
        "state": "wet"
    })

    current_time += interval

for i, record in enumerate(records):
    if i < 10 or i >= len(records) - 2:
        record["raw_value"] = 1
        record["state"] = "dry"
    else:
        record["raw_value"] = 0
        record["state"] = "wet"

df = pd.DataFrame(records)
df.to_csv("moisture_log.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print(f"Generated {len(df)} records")
print(df)

times = pd.to_datetime(df["timestamp"])
diffs = times.diff().dropna()

print("First time:", times.iloc[0])
print("Last time:", times.iloc[-1])
print("Intervals:", diffs.unique())
