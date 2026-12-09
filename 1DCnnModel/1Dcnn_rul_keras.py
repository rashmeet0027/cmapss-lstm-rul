
import keras
import numpy as np
import pandas as pd
from keras import layers
from sklearn.cluster import KMeans


MODEL_NAME = "1D CNN (Keras)"   #Name for top of evaluation.txt
RESULTS_FILE = "evaluation.txt"        # results are saved here
DATA_DIR = "../data"
SUBSET = "FD001"            # FD001 .. FD004

if SUBSET in ("FD001", "FD003"):
    WINDOW = 40
else:
    WINDOW = 30
RUL_CAP = 125
DEV_FRAC = 0.2
SPLIT_SEED = 42
SEEDS = [0, 1, 2, 3, 4]

EPOCHS = 200
PATIENCE = 25
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
FILTERS = 10
KERNEL = 10
DROPOUT = 0.5
SHOW_EPOCHS = False         # True: print train/dev RMSE after every epoch

FAIL_WINDOW = 30            # classification, true RUL <= 30 cycles = "fails soon"

COLS = ["unit", "cycle", "set1", "set2", "set3",
        "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
        "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21"]
SETTINGS = ["set1", "set2", "set3"]

#These features are constant so they provide no information, dropped
FEATURES = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
MULTI_REGIME = SUBSET in ("FD002", "FD004")

"""Get the data"""
def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train_{SUBSET}.txt", sep=r"\s+", header=None, names=COLS)
    test = pd.read_csv(f"{DATA_DIR}/test_{SUBSET}.txt", sep=r"\s+", header=None, names=COLS)
    true_rul = pd.read_csv(f"{DATA_DIR}/RUL_{SUBSET}.txt", header=None)[0].values.astype(np.float32)
    max_cycle = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = np.minimum(max_cycle - train["cycle"], RUL_CAP)
    return train, test, true_rul


"""Split the data"""
def split_engines(train):
    units = train["unit"].unique()
    rng = np.random.RandomState(SPLIT_SEED)
    rng.shuffle(units)
    n_dev = int(round(len(units) * DEV_FRAC))
    dev_units = units[:n_dev]
    return train[~train.unit.isin(dev_units)], train[train.unit.isin(dev_units)]


class Normalizer:

    def fit(self, df):
        if MULTI_REGIME:
            self.kmeans = KMeans(n_clusters=6, n_init=10, random_state=SPLIT_SEED).fit(df[SETTINGS].values)
        regime = self.regime(df)
        self.stats = {}
        for r in np.unique(regime):
            mean = df.loc[regime == r, FEATURES].mean().values
            std = df.loc[regime == r, FEATURES].std().values
            self.stats[r] = (mean, std)
        return self

    def regime(self, df):
        if MULTI_REGIME:
            return self.kmeans.predict(df[SETTINGS].values)
        else:
            return np.zeros(len(df), dtype=int)

    def transform(self, df):
        df = df.copy()
        regime = self.regime(df)
        x = df[FEATURES].values.astype(np.float32)
        for r, (mean, std) in self.stats.items():
            x[regime == r] = (x[regime == r] - mean) / (std + 1e-8)
        df[FEATURES] = x
        return df


def pad_front(a):
    if len(a) >= WINDOW:
        return a
    padding = np.repeat(a[:1], WINDOW - len(a), axis=0)
    return np.vstack([padding, a])


def sliding_windows(df):
    X = []
    y = []
    for _, g in df.groupby("unit"):
        a = pad_front(g[FEATURES].values)
        r = np.concatenate([np.full(len(a) - len(g), g["RUL"].iloc[0]), g["RUL"].values])
        for end in range(WINDOW, len(a) + 1):
            X.append(a[end - WINDOW:end])
            y.append(r[end - 1])
    return np.array(X, np.float32), np.array(y, np.float32)


def last_windows(df):
    units = sorted(df["unit"].unique())
    X = []
    for u in units:
        engine = df[df.unit == u][FEATURES].values
        X.append(pad_front(engine)[-WINDOW:])
    return np.array(X, np.float32), np.array(units)


def build_model():
    init = keras.initializers.GlorotNormal()
    inp = keras.Input(shape=(WINDOW, len(FEATURES)))
    x = inp
    for _ in range(4):
        x = layers.Conv1D(FILTERS, KERNEL, padding="same", activation="tanh", kernel_initializer=init)(x)
    x = layers.Conv1D(1, 3, padding="same", activation="tanh", kernel_initializer=init)(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(100, activation="tanh", kernel_initializer=init)(x)
    out = layers.Dense(1, kernel_initializer=init)(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss="mse",
                  metrics=[keras.metrics.RootMeanSquaredError(name="rmse")])
    return model


class PrintEpoch(keras.callbacks.Callback):

    def on_train_begin(self, logs=None):
        print(f"  {'Epoch':>5}  {'Train RMSE':>10}  {'Dev RMSE':>8}")

    def on_epoch_end(self, epoch, logs=None):
        print(f"  {epoch + 1:>5}  {logs['rmse']:>10.2f}  {logs['val_rmse']:>8.2f}")


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred, true):
    return float(np.mean(np.abs(pred - true)))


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


def main():
    train, test, true_rul = load_data()
    train_df, dev_df = split_engines(train)
    norm = Normalizer().fit(train_df)
    X_train, y_train = sliding_windows(norm.transform(train_df))
    X_dev, y_dev = sliding_windows(norm.transform(dev_df))
    X_test, test_units = last_windows(norm.transform(test))

    lines = []

    def report(text):
        print(text)
        lines.append(text)

    report(f"Model: {MODEL_NAME}\n")
    report(f"{SUBSET} | engines: {train_df.unit.nunique()} train, {dev_df.unit.nunique()} dev, "
           f"{len(test_units)} test | window {WINDOW}\n")

    def row(cols):
        widths = [4, 10, 8, 12, 12]
        cells = []
        for i in range(len(cols)):
            cells.append(f"{cols[i]:>{widths[i]}}")
        return "  ".join(cells)

    header = row(["Seed", "Best epoch", "Dev RMSE", "Test RMSE", "Test MAE"])
    if not SHOW_EPOCHS:
        report(header)

    preds = []
    runs = []
    rows = []
    for seed in SEEDS:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        if SHOW_EPOCHS:
            print(f"Seed {seed}")
        model = build_model()
        callbacks = []
        if SHOW_EPOCHS:
            callbacks.append(PrintEpoch())
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor="val_rmse", factor=0.5, patience=5))
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_rmse", patience=PATIENCE,
                                                       restore_best_weights=True))
        hist = model.fit(X_train, y_train, validation_data=(X_dev, y_dev), epochs=EPOCHS, batch_size=BATCH_SIZE,
                         verbose=0, callbacks=callbacks)

        pred = np.clip(keras.ops.convert_to_numpy(model(X_test, training=False)).ravel(), 0, None)
        run = {"seed": seed, "epochs": len(hist.history["loss"]),
               "best_epoch": int(np.argmin(hist.history["val_rmse"])) + 1,
               "dev_rmse": float(min(hist.history["val_rmse"]))}
        run.update(all_metrics(pred, true_rul))
        rows.append(row([seed, f"{run['best_epoch']} / {run['epochs']}", f"{run['dev_rmse']:.2f}",
                         f"{run['rmse']:.2f}", f"{run['mae']:.2f}"]))
        if SHOW_EPOCHS:
            print()
        else:
            report(rows[-1])
        runs.append(run)
        preds.append(pred)

    if SHOW_EPOCHS:
        report(header)
        for r in rows:
            report(r)
    def mean_std(key):
        values = []
        for r in runs:
            values.append(r[key])
        return f"{np.mean(values):.2f} ± {np.std(values):.2f}"

    report("-" * len(header))
    report(f"{'Mean ± std':<26}{mean_std('rmse'):>14}{mean_std('mae'):>14}")

    ensemble = np.mean(preds, axis=0)
    ens = all_metrics(ensemble, true_rul)
    n_soon = ens["tp"] + ens["fn"]

    report(f"\nEnsemble of {len(SEEDS)} models, held-out test set ({len(true_rul)} engines)")
    report(f"  RMSE       {ens['rmse']:7.2f}  cycles")
    report(f"  MAE        {ens['mae']:7.2f}  cycles")
    report(f"\n  Fails within {FAIL_WINDOW} cycles? ({n_soon} of {len(true_rul)} engines do)")
    report(f"                   predicted: fails soon   predicted: safe")
    report(f"  actual: fails soon      TP = {ens['tp']:<3}             FN = {ens['fn']}")
    report(f"  actual: safe            FP = {ens['fp']:<3}             TN = {ens['tn']}")
    report(f"  Precision  {ens['precision']:7.3f}")
    report(f"  Recall     {ens['recall']:7.3f}")
    report(f"  F1-score   {ens['f1']:7.3f}")
    report(f"  Accuracy   {ens['accuracy']:7.3f}")
    report(f"  Error      {ens['error']:7.3f}")

    # save everything that was reported, with the model name on top
    f = open(RESULTS_FILE, "w")
    f.write("\n".join(lines) + "\n")
    f.close()
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
