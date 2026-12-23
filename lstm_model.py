import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# 读取预处理后的数据
data = pd.read_csv("preprocessed_moisture.csv")

# 按时间排序
data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp")

# 使用归一化后的数值
values = data["normalized_value"].values

# 检查数据长度
if len(values) < 10:
    raise ValueError("数据量太少，无法构建 LSTM 样本。")

# 使用前 5 个数据预测下一个数据
look_back = 5

X = []
y = []

for i in range(len(values) - look_back):
    X.append(values[i:i + look_back])
    y.append(values[i + look_back])

X = np.array(X)
y = np.array(y)

# 划分训练集和测试集，按时间顺序划分
train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]
y_train = y[:train_size]
y_test = y[train_size:]

# LSTM 输入形状：样本数、时间步、特征数
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# 创建 LSTM 模型
model = Sequential()
model.add(LSTM(32, activation="tanh", input_shape=(look_back, 1)))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")

# 提前停止训练，避免过拟合
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# 训练模型
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=8,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# 预测测试集
y_pred = model.predict(X_test, verbose=0).flatten()

# 计算评价指标
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")

# 保存预测结果
result = pd.DataFrame({
    "actual": y_test,
    "predicted": y_pred
})
result.to_csv("lstm_predictions.csv", index=False)

# 绘制真实值与预测值
plt.figure(figsize=(10, 5))
plt.plot(y_test, label="Actual", marker="o")
plt.plot(y_pred, label="LSTM Predicted", marker="x")
plt.title("LSTM Prediction Results")
plt.xlabel("Test Samples")
plt.ylabel("Normalized Soil Moisture")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("lstm_prediction.png", dpi=300)
plt.show()

# 使用最后 5 个数据预测未来 12 个时间点
future_steps = 12
current_sequence = values[-look_back:].copy()
future_predictions = []

for _ in range(future_steps):
    input_data = current_sequence.reshape((1, look_back, 1))
    next_value = model.predict(input_data, verbose=0)[0][0]
    future_predictions.append(float(next_value))
    current_sequence = np.append(current_sequence[1:], next_value)

# 保存未来 12 个时间点的预测结果
future_timestamps = pd.date_range(
    start=data["timestamp"].iloc[-1] + pd.Timedelta(minutes=30),
    periods=future_steps,
    freq="30min"
)

future_df = pd.DataFrame({
    "timestamp": future_timestamps,
    "predicted_normalized_value": future_predictions
})
future_df.to_csv("lstm_future_12_steps.csv", index=False)

print("\nFuture 12-step predictions:")
print(future_df)

# 绘制未来 12 个时间点预测
plt.figure(figsize=(10, 5))
plt.plot(
    data["timestamp"],
    data["normalized_value"],
    label="Historical Data"
)
plt.plot(
    future_timestamps,
    future_predictions,
    label="Future 12-Step Prediction",
    marker="o"
)
plt.title("LSTM Future 12-Step Prediction")
plt.xlabel("Timestamp")
plt.ylabel("Normalized Soil Moisture")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("lstm_future_prediction.png", dpi=300)
plt.show()
