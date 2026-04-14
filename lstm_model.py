import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

print("Loading data...")

train = pd.read_csv("train_data.csv")
test = pd.read_csv("test_data.csv")

# Inputs
features = ['t2m','d2m','sp','u10','v10','tcwv']

X_train = train[features]
X_test = test[features]

y_train = train['tp']
y_test = test['tp']

# Normalize
scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to dataframe again
X_train = pd.DataFrame(X_train, columns=features)
X_test = pd.DataFrame(X_test, columns=features)

# Sequence creation (24 hours input → 6 hour prediction)

def create_sequences(data, target, seq_length=24, future_step=6):

    X = []
    y = []

    for i in range(len(data) - seq_length - future_step):
        X.append(data.iloc[i:i+seq_length].values)
        y.append(target.iloc[i+seq_length+future_step])

    return np.array(X), np.array(y)

X_train_seq, y_train_seq = create_sequences(X_train, y_train)
X_test_seq, y_test_seq = create_sequences(X_test, y_test)

print("Train shape:", X_train_seq.shape)
print("Test shape:", X_test_seq.shape)

# LSTM model

model = Sequential([
    LSTM(32, input_shape=(X_train_seq.shape[1], X_train_seq.shape[2])),
    Dense(16, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

model.summary()

history = model.fit(
    X_train_seq,
    y_train_seq,
    epochs=10,
    batch_size=32,
    validation_data=(X_test_seq, y_test_seq)
)

# Prediction

pred = model.predict(X_test_seq)

# Metrics

rmse = np.sqrt(mean_squared_error(y_test_seq, pred))
r2 = r2_score(y_test_seq, pred)

# Correlation coefficient
cc = np.corrcoef(y_test_seq.flatten(), pred.flatten())[0,1]

print("\nResults:")
print("RMSE:", rmse)
print("R2 Score:", r2)
print("Correlation Coefficient (CC):", cc)

# Visualization

plt.figure(figsize=(10,5))
plt.plot(y_test_seq[:100], label="Actual Rainfall")
plt.plot(pred[:100], label="Predicted Rainfall")
plt.legend()
plt.title("6 Hour Ahead Rainfall Prediction (LSTM)")
plt.xlabel("Time Step")
plt.ylabel("Rainfall")
plt.show()