# COMP379 Final Project - LSTM model for predicting Remaining Useful Life (RUL)
# Dataset: NASA C-MAPSS, subset FD001
# Goal: for each test engine, predict how many cycles it has left before it fails

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

seeds = [0, 1, 2, 3, 4]  # train 5 models with different seeds
fail_window = 30  # for classification: true RUL <= 30 cycles means "fails soon"
max_rul = 125  # cap for the training RUL
window = 30  # number of cycles the LSTM looks at
epochs = 20
batch_size = 256

# fix the seed for the train/dev split so we get the same 20 dev engines every run
np.random.seed(42)


# 1. Load the data
# the files have no header, so we name the 26 columns ourselves
# engine id, cycle number, 3 operating settings, 21 sensors (s1..s21)
columns = ["unit", "cycle", "setting1", "setting2", "setting3"]
for i in range(1, 22):
    columns.append("s" + str(i))

train_data = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=columns)
test_data = pd.read_csv("data/test_FD001.txt", sep=r"\s+", header=None, names=columns)
# true remaining life of each test engine
# NOT capped, so we are scored against the real answers
test_rul = pd.read_csv("data/RUL_FD001.txt", header=None)[0].values

# training engines run until they fail, so RUL = last cycle - current cycle
max_cycle = train_data.groupby("unit")["cycle"].max()
train_data["RUL"] = train_data["unit"].map(max_cycle) - train_data["cycle"]

# cap the training RUL (a brand new engine and a slightly used one look the same in the sensors)
train_data["RUL"] = train_data["RUL"].clip(upper=max_rul)


# 2. Split: train (80 engines) and dev (20 engines)
# The test set is the official test file and is only used at the end.
# we split by ENGINE, not by row. If rows from the same engine ended up in both
# train and dev, the dev score would look better than it really is.
engines = train_data["unit"].unique()
np.random.shuffle(engines)
dev_engines = engines[:20]

is_dev = train_data["unit"].isin(dev_engines)
dev_data = train_data[is_dev].copy()
train_data = train_data[is_dev == False].copy()


# 3. Preprocessing
# These are the sensors we keep. The other 6 (s1, s5, s10, s16, s18, s19)
# never change in FD001, so they don't tell us anything about wear.
sensors = ["s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

# normalize using the mean and std of the TRAINING data only
# (using dev/test statistics would leak information from data the model shouldn't see)
mean = train_data[sensors].mean()
std = train_data[sensors].std()
train_data[sensors] = (train_data[sensors] - mean) / std
dev_data[sensors] = (dev_data[sensors] - mean) / std
test_data[sensors] = (test_data[sensors] - mean) / std

# the LSTM looks at 30 cycles at a time; the label is the RUL at the last cycle
def make_sequences(data):
    X = []
    y = []
    for engine in data["unit"].unique():
        engine_data = data[data["unit"] == engine]
        values = engine_data[sensors].values
        rul = engine_data["RUL"].values
        # slide a 30-cycle window along the engine: cycles 1-30, 2-31, 3-32, ...
        for i in range(len(engine_data) - window + 1):
            X.append(values[i:i + window])
            y.append(rul[i + window - 1])
    return np.array(X), np.array(y)

X_train, y_train = make_sequences(train_data)
X_dev, y_dev = make_sequences(dev_data)

# for the test set we only use the last 30 cycles of each engine,
# because we want one prediction per engine at the point where its data stops
X_test = []
for engine in test_data["unit"].unique():
    engine_data = test_data[test_data["unit"] == engine]
    X_test.append(engine_data[sensors].values[-window:])
X_test = np.array(X_test)

# divide RUL by max_rul so the targets are between 0 and 1 (trains much faster)
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train / max_rul, dtype=torch.float32)
X_dev = torch.tensor(X_dev, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

# 4. LSTM model
# The LSTM reads the 30 cycles one at a time and keeps a "memory" (hidden state)
# of what it has seen so far. After the last cycle, a linear layer turns that
# memory into one number: the predicted RUL.
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 15 sensors in, 64 hidden units, 2 LSTM layers stacked on top of each other
        self.lstm = nn.LSTM(input_size=len(sensors), hidden_size=64, num_layers=2, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        last_step = output[:, -1, :]  # output at the last cycle of the sequence
        return self.fc(last_step).squeeze()

# 5. Metrics
def rmse(pred, true):
    return np.sqrt(np.mean((pred - true) ** 2))

def mae(pred, true):
    return np.mean(np.abs(pred - true))

# turn the RUL predictions into "fails within 30 cycles?" yes/no and count the confusion matrix
def all_metrics(pred, true):
    tp = 0
    fp = 0
    fn = 0
    tn = 0
    for i in range(len(true)):
        actual_soon = true[i] <= fail_window
        predicted_soon = pred[i] <= fail_window
        if actual_soon and predicted_soon:
            tp += 1
        elif predicted_soon:
            fp += 1
        elif actual_soon:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    error = (fp + fn) / (tp + fp + fn + tn)

    return {"rmse": rmse(pred, true), "mae": mae(pred, true),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": 1 - error, "error": error}

# 6. Train one model per seed and evaluate it on the test set
# everything we print also gets added to this string, so we can save it to a file at the end
output = "Model: LSTM (PyTorch)\n"
output += "FD001, 80 train engines, 20 dev engines, " + str(len(test_rul)) + " test engines, window = " + str(window) + "\n\n"
print(output)

preds = []
runs = []
for seed in seeds:
    torch.manual_seed(seed)
    model = LSTMModel()
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # keep the model from the epoch with the lowest dev RMSE (to avoid overfitting)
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
            dev_pred = model(X_dev).numpy() * max_rul  # back to cycles
        dev_rmse = rmse(dev_pred, y_dev)

        if dev_rmse < best_dev_rmse:
            best_dev_rmse = dev_rmse
            best_epoch = epoch + 1
            torch.save(model.state_dict(), "best_model.pt")

    # test the best model of this seed (negative predictions don't make sense, so clip at 0)
    model.load_state_dict(torch.load("best_model.pt"))
    model.eval()
    with torch.no_grad():
        test_pred = np.clip(model(X_test).numpy() * max_rul, 0, None)

    run = all_metrics(test_pred, test_rul)
    runs.append(run)
    preds.append(test_pred)

    line = (f"Seed {seed}: best epoch {best_epoch}/{epochs}, dev RMSE {best_dev_rmse:.2f}, "
            f"test RMSE {run['rmse']:.2f}, test MAE {run['mae']:.2f}")
    print(line)
    output += line + "\n"

# average and spread over the 5 seeds
rmses = []
maes = []
for r in runs:
    rmses.append(r["rmse"])
    maes.append(r["mae"])
summary = f"\nAverage over all seeds: test RMSE {np.mean(rmses):.2f} (std {np.std(rmses):.2f}), test MAE {np.mean(maes):.2f} (std {np.std(maes):.2f})\n"
print(summary)
output += summary

# 7. Ensemble: average the predictions of the 5 models
ensemble = np.mean(preds, axis=0)
ens = all_metrics(ensemble, test_rul)

results = "\nEnsemble of the 5 models on the test set (" + str(len(test_rul)) + " engines):\n"
results += f"RMSE: {ens['rmse']:.2f} cycles\n"
results += f"MAE: {ens['mae']:.2f} cycles\n"
results += "\nClassification (does the engine fail within " + str(fail_window) + " cycles?)\n"
results += "Engines that actually fail within " + str(fail_window) + " cycles: " + str(ens["tp"] + ens["fn"]) + "\n"
results += "TP = " + str(ens["tp"]) + ", FP = " + str(ens["fp"]) + ", FN = " + str(ens["fn"]) + ", TN = " + str(ens["tn"]) + "\n"
results += f"Precision: {ens['precision']:.3f}\n"
results += f"Recall: {ens['recall']:.3f}\n"
results += f"F1-score: {ens['f1']:.3f}\n"
results += f"Accuracy: {ens['accuracy']:.3f}\n"
results += f"Error: {ens['error']:.3f}\n"
print(results)
output += results

with open("evaluation.txt", "w", encoding="utf-8") as f:
    f.write(output)
print("Results saved to evaluation.txt")
