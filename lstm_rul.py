# COMP379 Final Project - LSTM model for predicting Remaining Useful Life (RUL)
# Dataset: NASA C-MAPSS, subset FD001
# Goal: for each test engine, predict how many cycles it has left before it fails

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

MODEL_NAME = "LSTM (PyTorch)"     # name at the top of evaluation.txt
RESULTS_FILE = "evaluation.txt"   # results are saved here
SEEDS = [0, 1, 2, 3, 4]           # train 5 models with different seeds
FAIL_WINDOW = 30                  # classification: true RUL <= 30 cycles = "fails soon"

# fix the seed for the train/dev split so we get the same 20 dev engines every run
np.random.seed(42)

# ----------------------------------------------------------
# 1. Load the data
# ----------------------------------------------------------
# the files have no header, so we name the 26 columns ourselves:
# engine id, cycle number, 3 operating settings, 21 sensors (s1..s21)
columns = ["unit", "cycle", "setting1", "setting2", "setting3"]
for i in range(1, 22):
    columns.append("s" + str(i))

# values are separated by spaces, not commas
train_data = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=columns)
test_data = pd.read_csv("data/test_FD001.txt", sep=r"\s+", header=None, names=columns)
# true remaining life of each test engine (one number per engine)
# NOT capped, so we are scored against the real answers (same as the CNN)
test_rul = pd.read_csv("data/RUL_FD001.txt", header=None)[0].values

# training engines run until they fail, so:
# RUL = last cycle of the engine - current cycle
max_cycle = train_data.groupby("unit")["cycle"].max()
train_data["RUL"] = train_data["unit"].map(max_cycle) - train_data["cycle"]

# Cap the training RUL at 125 (a brand new engine and a slightly used one look the same in the sensors)
train_data["RUL"] = train_data["RUL"].clip(upper=125)

# ----------------------------------------------------------
# 2. Split: train (80 engines) and dev (20 engines)
#    The test set is the official test file and is only used at the end.
# ----------------------------------------------------------
# we split by ENGINE, not by row. If rows from the same engine ended up in both
# train and dev, the dev score would look better than it really is.
engines = train_data["unit"].unique()
np.random.shuffle(engines)
dev_engines = engines[:20]

# isin() checks if each row's engine is one of the dev engines, ~ means NOT
dev_data = train_data[train_data["unit"].isin(dev_engines)].copy()
train_data = train_data[~train_data["unit"].isin(dev_engines)].copy()

# ----------------------------------------------------------
# 3. Preprocessing
# ----------------------------------------------------------
# These are the sensors we keep. The other 6 (s1, s5, s10, s16, s18, s19)
# never change in FD001, so they don't tell us anything about wear.
sensors = ["s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

# Normalize each sensor to mean 0 and std 1, using the mean and std of the TRAINING data only
# (using dev/test statistics would leak information from data the model shouldn't see)
mean = train_data[sensors].mean()
std = train_data[sensors].std()
train_data[sensors] = (train_data[sensors] - mean) / std
dev_data[sensors] = (dev_data[sensors] - mean) / std
test_data[sensors] = (test_data[sensors] - mean) / std

# The LSTM looks at 30 cycles at a time instead of a single row.
# The label for each sequence is the RUL at its last cycle.
window = 30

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

# For the test set we only use the last 30 cycles of each engine,
# because we want one prediction per engine at the point where its data stops
X_test = []
for engine in test_data["unit"].unique():
    engine_data = test_data[test_data["unit"] == engine]
    X_test.append(engine_data[sensors].values[-window:])
X_test = np.array(X_test)

# Convert to tensors (PyTorch's version of numpy arrays).
# Divide RUL by 125 so the targets are between 0 and 1 (trains much faster).
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train / 125, dtype=torch.float32)
X_dev = torch.tensor(X_dev, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

# ----------------------------------------------------------
# 4. LSTM model
# ----------------------------------------------------------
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
        last_step = output[:, -1, :]      # output at the last cycle of the sequence
        return self.fc(last_step).squeeze()

# ----------------------------------------------------------
# 5. Metrics
# ----------------------------------------------------------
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
        if true[i] <= FAIL_WINDOW and pred[i] <= FAIL_WINDOW:
            tp += 1
        elif true[i] > FAIL_WINDOW and pred[i] <= FAIL_WINDOW:
            fp += 1
        elif true[i] <= FAIL_WINDOW and pred[i] > FAIL_WINDOW:
            fn += 1
        else:
            tn += 1

    precision = 0.0
    if tp + fp > 0:
        precision = tp / (tp + fp)
    recall = 0.0
    if tp + fn > 0:
        recall = tp / (tp + fn)
    f1 = 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    error = (fp + fn) / (tp + fp + fn + tn)

    return {"rmse": rmse(pred, true), "mae": mae(pred, true),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": 1 - error, "error": error}

# ----------------------------------------------------------
# 6. Train one model per seed and evaluate it on the test set
# ----------------------------------------------------------
epochs = 20       # number of passes over the whole training set
batch_size = 256  # number of sequences per weight update

# everything we print is also saved to evaluation.txt
lines = []
def report(text):
    print(text)
    lines.append(text)

report("Model: " + MODEL_NAME + "\n")
report("FD001 | engines: 80 train, 20 dev, " + str(len(test_rul)) + " test | window " + str(window) + "\n")
report(f"{'Seed':>4}  {'Best epoch':>10}  {'Dev RMSE':>8}  {'Test RMSE':>12}  {'Test MAE':>12}")

preds = []
runs = []
for seed in SEEDS:
    torch.manual_seed(seed)
    model = LSTMModel()
    loss_function = nn.MSELoss()   # mean squared error, since this is regression
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Keep the model from the epoch with the lowest dev RMSE (to avoid overfitting)
    best_dev_rmse = 1000
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        # shuffle the training sequences every epoch, then go through them in batches
        shuffled = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch_size):
            batch = shuffled[i:i + batch_size]
            optimizer.zero_grad()                              # clear old gradients
            prediction = model(X_train[batch])                 # forward pass
            loss = loss_function(prediction, y_train[batch])   # how wrong we are
            loss.backward()                                    # compute gradients
            optimizer.step()                                   # update the weights

        # check performance on the dev set after every epoch
        model.eval()
        with torch.no_grad():   # no training here, just predictions
            dev_pred = model(X_dev).numpy() * 125   # multiply by 125 to get back to cycles
        dev_rmse = rmse(dev_pred, y_dev)

        # save the model whenever it is the best one so far on dev
        if dev_rmse < best_dev_rmse:
            best_dev_rmse = dev_rmse
            best_epoch = epoch + 1
            torch.save(model.state_dict(), "best_model.pt")

    # test the best model of this seed (negative predictions don't make sense, so clip at 0)
    model.load_state_dict(torch.load("best_model.pt"))
    model.eval()
    with torch.no_grad():
        test_pred = np.clip(model(X_test).numpy() * 125, 0, None)

    run = all_metrics(test_pred, test_rul)
    runs.append(run)
    preds.append(test_pred)
    report(f"{seed:>4}  {str(best_epoch) + ' / ' + str(epochs):>10}  {best_dev_rmse:>8.2f}  "
           f"{run['rmse']:>12.2f}  {run['mae']:>12.2f}")

# average and spread over the 5 seeds
rmses = [r["rmse"] for r in runs]
maes = [r["mae"] for r in runs]
report("-" * 54)
report(f"{'Mean ± std':<26}{np.mean(rmses):>8.2f} ± {np.std(rmses):.2f}{np.mean(maes):>8.2f} ± {np.std(maes):.2f}")

# ----------------------------------------------------------
# 7. Ensemble: average the predictions of the 5 models
# ----------------------------------------------------------
ensemble = np.mean(preds, axis=0)
ens = all_metrics(ensemble, test_rul)
n_soon = ens["tp"] + ens["fn"]

report(f"\nEnsemble of {len(SEEDS)} models, held-out test set ({len(test_rul)} engines)")
report(f"  RMSE       {ens['rmse']:7.2f}  cycles")
report(f"  MAE        {ens['mae']:7.2f}  cycles")
report(f"\n  Fails within {FAIL_WINDOW} cycles? ({n_soon} of {len(test_rul)} engines do)")
report(f"                   predicted: fails soon   predicted: safe")
report(f"  actual: fails soon      TP = {ens['tp']:<3}             FN = {ens['fn']}")
report(f"  actual: safe            FP = {ens['fp']:<3}             TN = {ens['tn']}")
report(f"  Precision  {ens['precision']:7.3f}")
report(f"  Recall     {ens['recall']:7.3f}")
report(f"  F1-score   {ens['f1']:7.3f}")
report(f"  Accuracy   {ens['accuracy']:7.3f}")
report(f"  Error      {ens['error']:7.3f}")

# save everything that was reported, with the model name on top
f = open(RESULTS_FILE, "w", encoding="utf-8")
f.write("\n".join(lines) + "\n")
f.close()
print("\nResults saved to " + RESULTS_FILE)
