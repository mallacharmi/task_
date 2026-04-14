import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

print("Loading data...")

train = pd.read_csv("train_data.csv")
test = pd.read_csv("test_data.csv")

# Features
features = ['t2m','d2m','sp','u10','v10','tcwv']

X_train = train[features]
X_test = test[features]

# 🔥 Convert rainfall to classification (RAIN / NO RAIN)
y_train = (train['tp'] > 0).astype(int).values
y_test = (test['tp'] > 0).astype(int).values

# Scaling
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = pd.DataFrame(X_train, columns=features)
X_test = pd.DataFrame(X_test, columns=features)

# Create sequences
def create_sequences(data, target, seq_len=24, future=6):
    X, y = [], []
    for i in range(len(data) - seq_len - future):
        X.append(data.iloc[i:i+seq_len].values)
        y.append(target[i+seq_len+future])
    return np.array(X), np.array(y)

X_train_seq, y_train_seq = create_sequences(X_train, y_train)
X_test_seq, y_test_seq = create_sequences(X_test, y_test)

print("Train shape:", X_train_seq.shape)
print("Test shape:", X_test_seq.shape)

# Convert to tensors
X_train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_seq, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_seq, dtype=torch.float32)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 🔥 Positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# 🔥 Transformer Model
class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.pos_encoder = PositionalEncoding(6)

        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=6,
                nhead=2,
                dim_feedforward=64,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=3
        )

        self.fc = nn.Linear(6,1)

    def forward(self, x):
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.fc(x)
        return x

model = TransformerModel()

# 🔥 Classification loss
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Training Transformer (Classification)...")

for epoch in range(30):

    total_loss = 0

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        outputs = model(batch_X).squeeze()

        loss = criterion(outputs, batch_y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/30 Loss:", total_loss)

# Prediction
with torch.no_grad():
    outputs = model(X_test_tensor).squeeze()
    predictions = torch.sigmoid(outputs).numpy()

# Convert to 0/1
preds = (predictions > 0.5).astype(int)

# Accuracy
acc = accuracy_score(y_test_seq, preds)

print("\n🔥 Classification Results")
print("Accuracy:", acc)

# Confusion Matrix
cm = confusion_matrix(y_test_seq, preds)
print("Confusion Matrix:\n", cm)

# Plot
plt.figure(figsize=(10,5))
plt.plot(y_test_seq[:100], label="Actual")
plt.plot(preds[:100], label="Predicted")
plt.legend()
plt.title("Rainfall Prediction (Rain / No Rain)")
plt.show()