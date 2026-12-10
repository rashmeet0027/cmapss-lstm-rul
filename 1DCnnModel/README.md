
#Machine Used: MacbookPro

# 1D CNN for Remaining Useful Life — NASA C-MAPSS

Trains a 1D convolutional neural network using Keras to predict the remaining useful life of turbofan engines,
and evaluates it on the held-out C-MAPSS test set.

# Install dependencies

TensorFlow does not support the newest Python (3.15), so use Python 3.12

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install tensorflow scikit-learn pandas
```


# Run

```
source .venv/bin/activate
python 1Dcnn_rul.py
```

It trains 5 models (about 1 minute) and prints a per-model results table and the
ensemble's RMSE, MAE, confusion matrix, precision, recall, F1-score, accuracy, error

# Settings
```
Edit constants of 1Dcnn_rul.py:
 SUBSET
	Default: FD001
	 Dataset to use: FD001, FD002, FD003, FD004
DATA_DIR:
	Defualt: ../CMAPSSData
	Path to the dataset folder
SHOW_EPOCHS 
	Default: False 
	`True` prints train and dev RMSE after every epoch
FAIL_WINDOW
	 Defaulr: 30
	 An engine counts as "fails soon" if its RUL is at most this many cycles
```
