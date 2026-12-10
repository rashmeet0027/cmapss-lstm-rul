# COMP379 Final Project - MLP neural network and Linear Regression baseline
# Predicts Remaining Useful Life (RUL) on NASA C-MAPSS FD001

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor

SEEDS = [0, 1, 2, 3, 4]
FAIL_WINDOW = 30
MAX_ITER = 300

folder = Path(__file__).parent
data_folder = folder / "data"
if not data_folder.exists():
    data_folder = folder.parent / "data"

np.random.seed(42)

# load data
columns = ["unit", "cycle", "setting1", "setting2", "setting3"] + ["s" + str(i) for i in range(1, 22)]
train_data = pd.read_csv(data_folder / "train_FD001.txt", sep=r"\s+", header=None, names=columns)
test_data = pd.read_csv(data_folder / "test_FD001.txt", sep=r"\s+", header=None, names=columns)
test_rul = pd.read_csv(data_folder / "RUL_FD001.txt", header=None)[0].values

# RUL = last cycle - current cycle, capped at 125
max_cycle = train_data.groupby("unit")["cycle"].max()
train_data["RUL"] = (train_data["unit"].map(max_cycle) - train_data["cycle"]).clip(upper=125)

# split by engine: 20 dev, 80 train
engines = train_data["unit"].unique()
np.random.shuffle(engines)
dev_engines = engines[:20]
dev_data = train_data[train_data["unit"].isin(dev_engines)]
train_data = train_data[~train_data["unit"].isin(dev_engines)]

# drop engine id and constant columns, then scale (fit on train only)
features = [c for c in columns[1:] if train_data[c].nunique() > 1]
scaler = StandardScaler()
X_train = scaler.fit_transform(train_data[features])
X_dev = scaler.transform(dev_data[features])
y_train = train_data["RUL"].values
y_dev = dev_data["RUL"].values

# test set: last cycle of each engine
last_test = test_data.groupby("unit").tail(1).sort_values("unit")
X_test = scaler.transform(last_test[features])


def rmse(pred, true):
    return np.sqrt(np.mean((pred - true) ** 2))


def mae(pred, true):
    return np.mean(np.abs(pred - true))


def metrics(pred, true):
    soon = true <= FAIL_WINDOW
    pred_soon = pred <= FAIL_WINDOW
    tp = np.sum(soon & pred_soon)
    fp = np.sum(~soon & pred_soon)
    fn = np.sum(soon & ~pred_soon)
    tn = np.sum(~soon & ~pred_soon)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    error = (fp + fn) / len(true)
    return {"rmse": rmse(pred, true), "mae": mae(pred, true), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1, "accuracy": 1 - error, "error": error}


lines = []


def report(text):
    print(text)
    lines.append(text)


def report_classification(m):
    report(f"\n  Fails within {FAIL_WINDOW} cycles? ({m['tp'] + m['fn']} of {len(test_rul)} engines do)")
    report(f"                   predicted: fails soon   predicted: safe")
    report(f"  actual: fails soon      TP = {m['tp']:<3}             FN = {m['fn']}")
    report(f"  actual: safe            FP = {m['fp']:<3}             TN = {m['tn']}")
    report(f"  Precision  {m['precision']:7.3f}")
    report(f"  Recall     {m['recall']:7.3f}")
    report(f"  F1-score   {m['f1']:7.3f}")
    report(f"  Accuracy   {m['accuracy']:7.3f}")
    report(f"  Error      {m['error']:7.3f}")


# MLP: one model per seed
report("Model: MLP Neural Network (scikit-learn)\n")
report(f"FD001 | engines: {len(engines) - 20} train, 20 dev, {len(test_rul)} test | hidden layers 64, 32 | features {len(features)}\n")
report(f"{'Seed':>4}  {'Iterations':>10}  {'Dev RMSE':>8}  {'Test RMSE':>12}  {'Test MAE':>12}")

preds = []
for seed in SEEDS:
    model = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                         max_iter=MAX_ITER, random_state=seed)
    model.fit(X_train, y_train)
    dev_pred = np.clip(model.predict(X_dev), 0, None)
    test_pred = np.clip(model.predict(X_test), 0, None)
    preds.append(test_pred)
    iters = f"{model.n_iter_} / {MAX_ITER}"
    report(f"{seed:>4}  {iters:>10}  {rmse(dev_pred, y_dev):>8.2f}  "
           f"{rmse(test_pred, test_rul):>12.2f}  {mae(test_pred, test_rul):>12.2f}")

rmses = [rmse(p, test_rul) for p in preds]
maes = [mae(p, test_rul) for p in preds]
report("-" * 54)
report(f"{'Mean ± std':<26}{np.mean(rmses):>8.2f} ± {np.std(rmses):.2f}{np.mean(maes):>8.2f} ± {np.std(maes):.2f}")

# ensemble: average of the 5 models
ens = metrics(np.mean(preds, axis=0), test_rul)
report(f"\nEnsemble of {len(SEEDS)} models, held-out test set ({len(test_rul)} engines)")
report(f"  RMSE       {ens['rmse']:7.2f}  cycles")
report(f"  MAE        {ens['mae']:7.2f}  cycles")
report_classification(ens)

# baseline: Linear Regression
linear = LinearRegression().fit(X_train, y_train)
lin_dev_rmse = rmse(np.clip(linear.predict(X_dev), 0, None), y_dev)
lin = metrics(np.clip(linear.predict(X_test), 0, None), test_rul)
report("\n" + "=" * 54)
report(f"\nBaseline: Linear Regression, held-out test set ({len(test_rul)} engines)")
report(f"  Dev RMSE   {lin_dev_rmse:7.2f}  cycles")
report(f"  RMSE       {lin['rmse']:7.2f}  cycles")
report(f"  MAE        {lin['mae']:7.2f}  cycles")
report_classification(lin)

(folder / "evaluation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\nResults saved to evaluation.txt")
