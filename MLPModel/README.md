# MLP Neural Network for Remaining Useful Life - NASA C-MAPSS

Trains a simple neural network (scikit-learn MLPRegressor) to predict the remaining useful life of turbofan engines,
and compares it with a Linear Regression baseline on the held-out C-MAPSS test set.

# Install dependencies

```
pip install scikit-learn pandas numpy
```

# Run

From this folder:

```
python mlp_rul.py
```

It trains 5 models (seeds 0 to 4, about 1 minute) and prints a per-model results table and the
ensemble's RMSE, MAE, confusion matrix, precision, recall, F1-score, accuracy, error.
The Linear Regression baseline results are printed at the bottom. Everything is saved to evaluation.txt.

You will see a ConvergenceWarning from scikit-learn. That is expected, the MLP stops at 300 iterations
(we tried more iterations and the dev RMSE got slightly worse).

# Settings
```
Edit constants at the top of mlp_rul.py:
 SEEDS
	Default: [0, 1, 2, 3, 4]
	 Seeds for the 5 models
 FAIL_WINDOW
	 Default: 30
	 An engine counts as "fails soon" if its RUL is at most this many cycles
```

# Data
Uses ../data/train_FD001.txt, test_FD001.txt and RUL_FD001.txt (the data folder in this repo).
