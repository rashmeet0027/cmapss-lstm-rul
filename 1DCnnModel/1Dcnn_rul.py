import keras
import numpy as np
import pandas as pd
from keras import layers

MODEL_NAME = "1D CNN"
RESULTS_FILE = "evaluation.txt"
DATA_DIR = "../data"
SUBSET = "FD001"

BATCH = 40

RUL_CAP = 125
DEV_FRAC = 0.2
SPLIT_SEED = 42
SEEDS = [0, 1, 2, 3, 4]

EPOCHS = 200
PATIENCE = 25
BATCH_SIZE = 256
LEARNING_RATE = 0.001
FILTERS = 10
KERNEL = 10
DROPOUT = 0.5

FAIL_WINDOW = 30

COLUMNS = ["unit", "cycle", "set1", "set2", "set3",
           "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
           "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21"]

SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]



"""Downlaod the data from the path"""
def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train_{SUBSET}.txt", sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(f"{DATA_DIR}/test_{SUBSET}.txt", sep=r"\s+", header=None, names=COLUMNS)
    true_rul = pd.read_csv(f"{DATA_DIR}/RUL_{SUBSET}.txt", header=None)[0].values.astype(np.float32)

    last_cycle = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = np.minimum(last_cycle - train["cycle"], RUL_CAP)

    train["condition"] = train["set1"].round().astype(int)
    test["condition"] = test["set1"].round().astype(int)

    return train, test, true_rul


"""Split the data to train and dev"""
def split_data(train):
    engines = train["unit"].unique()
    rng = np.random.RandomState(SPLIT_SEED)
    rng.shuffle(engines)
    n_dev = int(round(len(engines) * DEV_FRAC))
    dev_engines = engines[:n_dev]

    train_part = train[~train["unit"].isin(dev_engines)]
    dev_part = train[train["unit"].isin(dev_engines)]
    return train_part, dev_part

"""Normalize the sensors"""
def normalize(train_part, df):
    values = df[SENSORS].values.astype(np.float32)
    for condition in train_part["condition"].unique():
        train_rows = train_part[train_part["condition"] == condition]
        mean = train_rows[SENSORS].mean().values
        std = train_rows[SENSORS].std().values

        rows = (df["condition"] == condition).values
        values[rows] = (values[rows] - mean) / (std + 1e-8)

    df = df.copy()
    df[SENSORS] = values
    return df

"""Create the windows for the model"""
def make_batch(df):
    X = []
    y = []
    for engine in sorted(df["unit"].unique()):
        rows = df[df["unit"] == engine]
        sensors = rows[SENSORS].values

        rul = rows["RUL"].values
        for end in range(BATCH, len(rows) + 1):
            X.append(sensors[end - BATCH:end])
            y.append(rul[end - 1])

    return np.array(X, np.float32), np.array(y, np.float32)

"""Retain the previous window"""
def last_batch(df):
    X = []

    for engine in sorted(df["unit"].unique()):
        sensors = df[df["unit"] == engine][SENSORS].values

        while len(sensors) < BATCH:
            sensors = np.vstack([sensors[:1], sensors])
        X.append(sensors[-BATCH:])

    return np.array(X, np.float32)


"""Building the model using keras"""
def build_model():
    init = keras.initializers.GlorotNormal()
    inputs = keras.Input(shape=(BATCH, len(SENSORS)))

    x = layers.Conv1D(FILTERS, KERNEL, padding="same", activation="tanh", kernel_initializer=init)(inputs)
    x = layers.Conv1D(FILTERS, KERNEL, padding="same", activation="tanh", kernel_initializer=init)(x)
    x = layers.Conv1D(FILTERS, KERNEL, padding="same", activation="tanh", kernel_initializer=init)(x)
    x = layers.Conv1D(FILTERS, KERNEL, padding="same", activation="tanh", kernel_initializer=init)(x)
    x = layers.Conv1D(1, 3, padding="same", activation="tanh", kernel_initializer=init)(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(100, activation="tanh", kernel_initializer=init)(x)
    output = layers.Dense(1, kernel_initializer=init)(x)

    model = keras.Model(inputs, output)
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE),
                  loss="mse",
                  metrics=[keras.metrics.RootMeanSquaredError(name="rmse")])
    return model


"""Get the evaluation metrics"""
def evaluate(pred, true):
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    mae = float(np.mean(np.abs(pred - true)))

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
    accuracy = 1 - error

    return {"rmse": rmse, "mae": mae, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": accuracy, "error": error}


def main():

    """Split the data, make batches"""
    train, test, true_rul = load_data()
    train_part, dev_part = split_data(train)
    X_train, y_train = make_batch(normalize(train_part, train_part))
    X_dev, y_dev = make_batch(normalize(train_part, dev_part))
    X_test = last_batch(normalize(train_part, test))

    lines = []

    """Function helper to cretate the evaluation text file"""
    def report(text):
        print(text)
        lines.append(text)

    report(f"Model: {MODEL_NAME}\n")
    report(f"{SUBSET} | engines: {train_part['unit'].nunique()} train, {dev_part['unit'].nunique()} dev, "
           f"{len(X_test)} test | window {BATCH}\n")
    report("Seed  Best epoch  Dev RMSE     Test RMSE      Test MAE")

    all_predictions = []
    test_rmses = []
    test_maes = []
    """Run the model with the diffrent seeds"""
    for seed in SEEDS:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build_model()

        reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_rmse", factor=0.5, patience=5)
        early_stop = keras.callbacks.EarlyStopping(monitor="val_rmse", patience=PATIENCE,
                                                   restore_best_weights=True)
        history = model.fit(X_train, y_train, validation_data=(X_dev, y_dev),
                            epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
                            callbacks=[reduce_lr, early_stop])

        pred = keras.ops.convert_to_numpy(model(X_test, training=False)).ravel()
        pred = np.clip(pred, 0, None)
        result = evaluate(pred, true_rul)

        dev_rmses = history.history["val_rmse"]
        best_epoch = int(np.argmin(dev_rmses)) + 1
        epochs_text = f"{best_epoch} / {len(dev_rmses)}"
        report(f"{seed:>4}  {epochs_text:>10}  {min(dev_rmses):>8.2f}  "
               f"{result['rmse']:>12.2f}  {result['mae']:>12.2f}")

        all_predictions.append(pred)
        test_rmses.append(result["rmse"])
        test_maes.append(result["mae"])

    rmse_text = f"{np.mean(test_rmses):.2f} ± {np.std(test_rmses):.2f}"
    mae_text = f"{np.mean(test_maes):.2f} ± {np.std(test_maes):.2f}"
    report("-" * 54)
    report(f"{'Mean ± std':<26}{rmse_text:>14}{mae_text:>14}")

    ensemble = np.mean(all_predictions, axis=0)
    ens = evaluate(ensemble, true_rul)
    fails_soon = ens["tp"] + ens["fn"]

    report(f"\nEnsemble of {len(SEEDS)} models, held-out test set ({len(true_rul)} engines)")
    report(f"  RMSE       {ens['rmse']:7.2f}  cycles")
    report(f"  MAE        {ens['mae']:7.2f}  cycles")
    report(f"\n  Fails within {FAIL_WINDOW} cycles? ({fails_soon} of {len(true_rul)} engines do)")
    report(f"                   predicted: fails soon   predicted: safe")
    report(f"  actual: fails soon      TP = {ens['tp']:<3}             FN = {ens['fn']}")
    report(f"  actual: safe            FP = {ens['fp']:<3}             TN = {ens['tn']}")
    report(f"  Precision  {ens['precision']:7.3f}")
    report(f"  Recall     {ens['recall']:7.3f}")
    report(f"  F1-score   {ens['f1']:7.3f}")
    report(f"  Accuracy   {ens['accuracy']:7.3f}")
    report(f"  Error      {ens['error']:7.3f}")

    file = open(RESULTS_FILE, "w")
    file.write("\n".join(lines) + "\n")
    file.close()
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
