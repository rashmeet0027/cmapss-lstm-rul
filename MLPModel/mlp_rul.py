# COMP379 Final Project - MLP neural network (and Linear Regression baseline)
# for predicting Remaining Useful Life (RUL)
# Dataset: NASA C-MAPSS, subset FD001
# Goal: for each test engine, predict how many cycles it has left before it fails

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor

MODEL_NAME = "MLP Neural Network (scikit-learn)"   # name at the top of evaluation.txt
RESULTS_FILE = "evaluation.txt"                    # results are saved here
SEEDS = [0, 1, 2, 3, 4]                            # train 5 models with different seeds
FAIL_WINDOW = 30                                   # classification: true RUL <= 30 cycles = "fails soon"

# the data folder can be next to this file or one folder up
data_folder = Path(__file__).parent / "data"
if not data_folder.exists():
    data_folder = Path(__file__).parent.parent / "data"

# fix the seed for the train/dev split so we get the same 20 dev engines every run
np.random.seed(42)

# ----------------------------------------------------------
# 1. Load the data
# ----------------------------------------------------------
# engine id, cycle number, 3 operating settings, 21 sensors (s1..s21)
columns = ["unit", "cycle", "setting1", "setting2", "setting3"]
for i in range(1, 22):
    columns.append("s" + str(i))

train_data = pd.read_csv(data_folder / "train_FD001.txt", sep=r"\s+", header=None, names=columns)
test_data = pd.read_csv(data_folder / "test_FD001.txt", sep=r"\s+", header=None, names=columns)
# true remaining life of each test engine (one number per engine)
# NOT capped, so we are scored against the real answers (same as the LSTM and CNN)
test_rul = pd.read_csv(data_folder / "RUL_FD001.txt", header=None)[0].values

# training engines run until they fail, so RUL = last cycle - current cycle
max_cycle = train_data.groupby("unit")["cycle"].max()
train_data["RUL"] = train_data["unit"].map(max_cycle) - train_data["cycle"]

# cap the training RUL at 125 (a brand new engine and a slightly used one look the same in the sensors)
train_data["RUL"] = train_data["RUL"].clip(upper=125)

# ----------------------------------------------------------
# 2. Split: train (80 engines) and dev (20 engines)
# ----------------------------------------------------------
# split by ENGINE, not by row, so the same engine is never in both train and dev
engines = train_data["unit"].unique()
np.random.shuffle(engines)
dev_engines = engines[:20]
dev_data = train_data[train_data["unit"].isin(dev_engines)].copy()
train_data = train_data[~train_data["unit"].isin(dev_engines)].copy()

# ----------------------------------------------------------
# 3. Clean and normalize
# ----------------------------------------------------------
# drop the engine id and columns that never change in the training data
features = [c for c in columns[1:] if train_data[c].nunique() > 1]

# fit the scaler on the training engines only
# (using dev/test statistics would leak information from data the model shouldn't see)
scaler = StandardScaler()
X_train = scaler.fit_transform(train_data[features])
X_dev = scaler.transform(dev_data[features])
y_train = train_data["RUL"].values
y_dev = dev_data["RUL"].values

# for the test set we only use the LAST cycle of each engine (that's what RUL_FD001.txt is for)
last_test = test_data.groupby("unit").tail(1).sort_values("unit")
X_test = scaler.transform(last_test[features])

# ----------------------------------------------------------
# 4. Metrics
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

# everything we print is also saved to evaluation.txt
lines = []
def report(text):
    print(text)
    lines.append(text)

def report_classification(m):
    n_soon = m["tp"] + m["fn"]
    report(f"\n  Fails within {FAIL_WINDOW} cycles? ({n_soon} of {len(test_rul)} engines do)")
    report(f"                   predicted: fails soon   predicted: safe")
    report(f"  actual: fails soon      TP = {m['tp']:<3}             FN = {m['fn']}")
    report(f"  actual: safe            FP = {m['fp']:<3}             TN = {m['tn']}")
    report(f"  Precision  {m['precision']:7.3f}")
    report(f"  Recall     {m['recall']:7.3f}")
    report(f"  F1-score   {m['f1']:7.3f}")
    report(f"  Accuracy   {m['accuracy']:7.3f}")
    report(f"  Error      {m['error']:7.3f}")

# ----------------------------------------------------------
# 5. Train one MLP per seed and evaluate it on the test set
# ----------------------------------------------------------
max_iter = 300

report("Model: " + MODEL_NAME + "\n")
report("FD001 | engines: " + str(len(engines) - 20) + " train, 20 dev, " + str(len(test_rul))
       + " test | hidden layers 64, 32 | features " + str(len(features)) + "\n")
report(f"{'Seed':>4}  {'Iterations':>10}  {'Dev RMSE':>8}  {'Test RMSE':>12}  {'Test MAE':>12}")

preds = []
runs = []
for seed in SEEDS:
    model = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                         max_iter=max_iter, random_state=seed)
    model.fit(X_train, y_train)

    dev_pred = np.clip(model.predict(X_dev), 0, None)
    dev_rmse = rmse(dev_pred, y_dev)

    # negative predictions don't make sense, so clip at 0
    test_pred = np.clip(model.predict(X_test), 0, None)

    run = all_metrics(test_pred, test_rul)
    runs.append(run)
    preds.append(test_pred)
    report(f"{seed:>4}  {str(model.n_iter_) + ' / ' + str(max_iter):>10}  {dev_rmse:>8.2f}  "
           f"{run['rmse']:>12.2f}  {run['mae']:>12.2f}")

# average and spread over the 5 seeds
rmses = [r["rmse"] for r in runs]
maes = [r["mae"] for r in runs]
report("-" * 54)
report(f"{'Mean ± std':<26}{np.mean(rmses):>8.2f} ± {np.std(rmses):.2f}{np.mean(maes):>8.2f} ± {np.std(maes):.2f}")

# ----------------------------------------------------------
# 6. Ensemble: average the predictions of the 5 models
# ----------------------------------------------------------
ensemble = np.mean(preds, axis=0)
ens = all_metrics(ensemble, test_rul)

report(f"\nEnsemble of {len(SEEDS)} models, held-out test set ({len(test_rul)} engines)")
report(f"  RMSE       {ens['rmse']:7.2f}  cycles")
report(f"  MAE        {ens['mae']:7.2f}  cycles")
report_classification(ens)

# ----------------------------------------------------------
# 7. Baseline: Linear Regression (no randomness, so one run is enough)
# ----------------------------------------------------------
linear = LinearRegression()
linear.fit(X_train, y_train)
lin_dev_rmse = rmse(np.clip(linear.predict(X_dev), 0, None), y_dev)
lin = all_metrics(np.clip(linear.predict(X_test), 0, None), test_rul)

report("\n" + "=" * 54)
report("\nBaseline: Linear Regression, held-out test set (" + str(len(test_rul)) + " engines)")
report(f"  Dev RMSE   {lin_dev_rmse:7.2f}  cycles")
report(f"  RMSE       {lin['rmse']:7.2f}  cycles")
report(f"  MAE        {lin['mae']:7.2f}  cycles")
report_classification(lin)

# save everything that was reported, with the model name on top
f = open(Path(__file__).parent / RESULTS_FILE, "w", encoding="utf-8")
f.write("\n".join(lines) + "\n")
f.close()
print("\nResults saved to " + RESULTS_FILE)
