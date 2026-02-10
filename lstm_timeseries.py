import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

# -------------------------
# Data Generation
# -------------------------
np.random.seed(42)
timesteps = 500
t = np.arange(timesteps)

feature_1 = np.sin(0.02 * t) + 0.5 * np.random.randn(timesteps)
feature_2 = np.cos(0.02 * t) + 0.3 * np.random.randn(timesteps)
trend = 0.01 * t

target = feature_1 + feature_2 + trend + 0.2 * np.random.randn(timesteps)

data = pd.DataFrame({
    "feature_1": feature_1,
    "feature_2": feature_2,
    "target": target
})

# -------------------------
# Sequence Preparation
# -------------------------
scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

def create_sequences(data, window=20):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window, :-1])
        y.append(data[i+window, -1])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -------------------------
# LSTM Model
# -------------------------
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMModel(input_size=2)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

for epoch in range(10):
    optimizer.zero_grad()
    out = model(X_train_t)
    loss = criterion(out, y_train_t)
    loss.backward()
    optimizer.step()

# -------------------------
# Evaluation
# -------------------------
X_test_t = torch.tensor(X_test, dtype=torch.float32)
preds = model(X_test_t).detach().numpy()

mae = mean_absolute_error(y_test, preds)
rmse = mean_squared_error(y_test, preds) ** 0.5

print("Model evaluation completed")
print("MAE:", mae)
print("RMSE:", rmse)

# -------------------------
# Baseline ARIMA
# -------------------------

arima = ARIMA(data["target"], order=(5,1,0)).fit()
print("ARIMA baseline completed")