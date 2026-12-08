# COMP379 Final Project - LSTM model for predicting Remaining Useful Life (RUL)
# Dataset: NASA C-MAPSS, subset FD001

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)

# ----------------------------------------------------------
# 1. Load the data
# ----------------------------------------------------------
columns = ["unit", "cycle", "setting1", "setting2", "setting3"]
for i in range(1, 22):
    columns.append("s" + str(i))

train_data = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=columns)
test_data = pd.read_csv("data/test_FD001.txt", sep=r"\s+", header=None, names=columns)
test_rul = pd.read_csv("data/RUL_FD001.txt", header=None)[0].values

# RUL for training data = last cycle of the engine - current cycle
max_cycle = train_data.groupby("unit")["cycle"].max()
train_data["RUL"] = train_data["unit"].map(max_cycle) - train_data["cycle"]

# Cap RUL at 125 (a brand new engine and a slightly used one look the same)
train_data["RUL"] = train_data["RUL"].clip(upper=125)
test_rul = np.minimum(test_rul, 125)

# ----------------------------------------------------------
# 2. Split: train (80 engines) and dev (20 engines)
#    The test set is the official test file and is only used at the end.
# ----------------------------------------------------------
engines = train_data["unit"].unique()
np.random.shuffle(engines)
dev_engines = engines[:20]

dev_data = train_data[train_data["unit"].isin(dev_engines)].copy()
train_data = train_data[~train_data["unit"].isin(dev_engines)].copy()

# ----------------------------------------------------------
# 3. Preprocessing
# ----------------------------------------------------------
# These sensors never change in FD001, so they are useless
sensors = ["s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

# Normalize using the mean and std of the TRAINING data only
mean = train_data[sensors].mean()
std = train_data[sensors].std()
train_data[sensors] = (train_data[sensors] - mean) / std
dev_data[sensors] = (dev_data[sensors] - mean) / std
test_data[sensors] = (test_data[sensors] - mean) / std

# Make sequences of 30 cycles. The label is the RUL at the last cycle of the sequence.
window = 30

def make_sequences(data):
    X = []
    y = []
    for engine in data["unit"].unique():
        engine_data = data[data["unit"] == engine]
        values = engine_data[sensors].values
        rul = engine_data["RUL"].values
        for i in range(len(engine_data) - window + 1):
            X.append(values[i:i + window])
            y.append(rul[i + window - 1])
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(train_data)
X_dev, y_dev = make_sequences(dev_data)

# For the test set we only use the last 30 cycles of each engine
X_test = []
for engine in test_data["unit"].unique():
    engine_data = test_data[test_data["unit"] == engine]
    X_test.append(engine_data[sensors].values[-window:])
X_test = np.array(X_test)

# Convert to tensors. Divide RUL by 125 so the targets are between 0 and 1 (trains much faster).
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train / 125, dtype=torch.float32)
X_dev = torch.tensor(X_dev, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

print("Train sequences:", X_train.shape)
print("Dev sequences:", X_dev.shape)
print("Test engines:", X_test.shape)

# ----------------------------------------------------------
# 4. LSTM model
# ----------------------------------------------------------
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=len(sensors), hidden_size=64, num_layers=2, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        last_step = output[:, -1, :]      # output at the last cycle of the sequence
        return self.fc(last_step).squeeze()

model = LSTMModel()
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ----------------------------------------------------------
# 5. Training
# ----------------------------------------------------------
epochs = 20
batch_size = 256

# Keep the model from the epoch with the lowest dev RMSE (to avoid overfitting)
best_dev_rmse = 1000
best_epoch = 0

for epoch in range(epochs):
    model.train()
    shuffled = torch.randperm(len(X_train))
    for i in range(0, len(X_train), batch_size):
        batch = shuffled[i:i + batch_size]
        optimizer.zero_grad()
        prediction = model(X_train[batch])
        loss = loss_function(prediction, y_train[batch])
        loss.backward()
        optimizer.step()

    # check performance on the dev set after every epoch
    model.eval()
    with torch.no_grad():
        dev_pred = model(X_dev).numpy() * 125
    dev_rmse = np.sqrt(np.mean((dev_pred - y_dev) ** 2))
    print("Epoch", epoch + 1, "- dev RMSE:", round(dev_rmse, 2))

    if dev_rmse < best_dev_rmse:
        best_dev_rmse = dev_rmse
        best_epoch = epoch + 1
        torch.save(model.state_dict(), "best_model.pt")

print("Best epoch:", best_epoch, "- dev RMSE:", round(best_dev_rmse, 2))

# ----------------------------------------------------------
# 6. Final evaluation on the test set (using the best model)
# ----------------------------------------------------------
model.load_state_dict(torch.load("best_model.pt"))
model.eval()
with torch.no_grad():
    test_pred = model(X_test).numpy() * 125

test_rmse = np.sqrt(np.mean((test_pred - test_rul) ** 2))
print("Test RMSE:", round(test_rmse, 2))
