"""
Train the final network once

The hyperparameters are the ones the notebook's search chose (section 6).
The steps are the notebook's: same cleaning, same split by year, same scaler,
same training callbacks, and the notebook's first seed. On the same computer
and library versions this gives exactly the notebook's seed-0 network; other
computers round a little differently (the notebook reports averages over 5 seeds).

Writes:
    model/aurora_ann.keras   the trained network
    model/scaler.joblib      the StandardScaler fit on the training years
    model/aurora_ann.npz     both as plain numpy arrays, for the app (no TensorFlow needed)
    model/config.json        inputs, cut-off, hyperparameters and test scores
"""

import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

import network
from features import FEATURES, LOG_FEATURES, add_time_features, clean, model_inputs

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'aurora_hourly.csv.gz'
OUT = ROOT / 'model'

# The combination the notebook's search chose (section 6)
HYPERPARAMETERS = {
    'n_layers': 4,
    'n_neurons': 128,
    'activation': 'tanh',
    'learning_rate': 0.0005781525589329859,
    'dropout': 0.2,
    'batch_size': 64,
    'max_epochs': 80,
}
SEED = 0  # the notebook's first seed


def build_model(n_layers, n_neurons, activation, learning_rate, dropout, n_inputs=len(FEATURES)):
    model = keras.Sequential([keras.Input(shape=(n_inputs,))])
    for _ in range(n_layers):
        model.add(layers.Dense(n_neurons, activation=activation))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation='sigmoid'))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss='binary_crossentropy')
    return model

def best_threshold(y_true, proba):
    """The cut-off between 0.05 and 0.90 with the best F1 (picked on validation only)."""
    thresholds = np.arange(0.05, 0.91, 0.01)
    return float(max(thresholds, key=lambda t: f1_score(y_true, proba >= t)))

def scores(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        'accuracy': accuracy_score(y_true, pred),
        'precision': precision_score(y_true, pred, zero_division=0),
        'recall': recall_score(y_true, pred),
        'f1': f1_score(y_true, pred),
        'roc_auc': roc_auc_score(y_true, proba),
    }

def main():
    # CPU only, with the same order of operations on every run (as in the notebook)
    tf.config.set_visible_devices([], 'GPU')
    tf.config.experimental.enable_op_determinism()

    data = clean(pd.read_csv(DATA, parse_dates=['time']))
    data = add_time_features(data).dropna(subset=FEATURES)
    X, y = model_inputs(data), data['aurora']

    year = data['time'].dt.year
    train, val, test = year <= 2016, year.between(2017, 2018), year >= 2019
    print(f"rows: train {train.sum():,}  validation {val.sum():,}  test {test.sum():,}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train])
    X_val, X_test = scaler.transform(X[val]), scaler.transform(X[test])

    keras.utils.set_random_seed(SEED)
    params = {k: v for k, v in HYPERPARAMETERS.items() if k not in ('batch_size', 'max_epochs')}
    model = build_model(**params)
    history = model.fit(
        X_train, y[train],
        validation_data=(X_val, y[val]),
        epochs=HYPERPARAMETERS['max_epochs'], batch_size=HYPERPARAMETERS['batch_size'],
        callbacks=[
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-5),
        ],
        verbose=2)
    best_epoch = int(np.argmin(history.history['val_loss'])) + 1

    predict = lambda X_s: model.predict(X_s, batch_size=4096, verbose=0).ravel()  # noqa: E731
    val_proba, test_proba = predict(X_val), predict(X_test)
    threshold = best_threshold(y[val], val_proba)
    test_scores = scores(y[test], test_proba, threshold)

    OUT.mkdir(exist_ok=True)
    model.save(OUT / 'aurora_ann.keras')
    joblib.dump(scaler, OUT / 'scaler.joblib')
    network.save(OUT / 'aurora_ann.npz', model, scaler)
    # the numpy copy must give the same chances as Keras
    difference = np.abs(network.Network(OUT / 'aurora_ann.npz').predict(X[test]) - test_proba).max()
    assert difference < 1e-5, f'numpy and Keras disagree by {difference}'
    config = {
        'features': FEATURES,
        'log_features': LOG_FEATURES,
        'threshold': round(threshold, 2),
        'hyperparameters': {**HYPERPARAMETERS, 'best_epoch': best_epoch},
        'split': {'train': '2008-2016', 'validation': '2017-2018', 'test': '2019-2022'},
        'rows': {'train': int(train.sum()), 'validation': int(val.sum()), 'test': int(test.sum())},
        'test_scores': {k: round(float(v), 6) for k, v in test_scores.items()},
        'validation_roc_auc': round(float(roc_auc_score(y[val], val_proba)), 6),
        'versions': {'tensorflow': tf.__version__, 'keras': keras.__version__},
    }
    (OUT / 'config.json').write_text(json.dumps(config, indent=2))

    print(f"\nbest epoch {best_epoch}, cut-off {threshold:.2f}, numpy copy within {difference:.1e} of Keras")
    print('test:', {k: round(float(v), 3) for k, v in test_scores.items()})
    print(f"saved to {OUT}/")

if __name__ == '__main__':
    main()
