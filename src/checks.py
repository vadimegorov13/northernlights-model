"""
Checks run outside the notebook: the numbers in the README's "Limits" section and on
the website's About page. Run after train.py, from the repo root:

    python src/checks.py

1. Simpler methods: the saved network against logistic regression, networks given
   fewer inputs and Kp alone, each set to catch the same share of aurora hours. Then
   how often the network beats Kp alone over 300 random redraws of the test nights,
   and a network trained on shuffled answers (it should score a coin flip, 0.5).
2. Per camera: the saved network on each camera's test hours, and on the test hours of
   the cameras outside the app's area (never used for training).
3. How far ahead: test ROC-AUC when the 12 space weather inputs are 1-48 hours old
   (place and time stay exact). Needs NASA's hourly OMNI files (about 3 MB a year),
   which are downloaded to data/omni/ on the first run.

Everything is scored on the test years (2019-2022). The networks trained here use the
saved model's settings and the notebook's 5 seeds, and their scores are averaged.
"""

import json
import os
import urllib.request
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from features import FEATURES, add_solar_wind_features, add_time_features, clean, model_inputs
from train import HYPERPARAMETERS, build_model

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]
SPACE_WEATHER = FEATURES[:12]  # solar wind and Kp: the inputs that are only known when measured
PLACE_TIME = FEATURES[12:]     # magnetic latitude, time of night, season, sun, moon: known for any hour
DELAYS = [0, 1, 2, 3, 6, 12, 24, 48]

OMNI_URL = 'https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat'
OMNI_COLS = {8: ('bt', 999.9), 15: ('by', 999.9), 16: ('bz', 999.9),
             23: ('density', 999.9), 24: ('speed', 9999.0), 38: ('kp10', 99.0)}  # column: (name, missing value)


def load_omni(years):
    """NASA's hourly OMNI solar wind and Kp, with the same derived columns as the dataset."""
    folder = ROOT / 'data' / 'omni'
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for year in years:
        path = folder / f'omni2_{year}.dat'
        if not path.exists():
            urllib.request.urlretrieve(OMNI_URL.format(year=year), path)
        raw = np.loadtxt(path)
        time = (pd.to_datetime(raw[:, 0].astype(int).astype(str), format='%Y')
                + pd.to_timedelta(raw[:, 1] - 1, 'D') + pd.to_timedelta(raw[:, 2], 'h'))
        frame = pd.DataFrame(index=time)
        for col, (name, missing) in OMNI_COLS.items():
            frame[name] = np.where(raw[:, col] >= missing, np.nan, raw[:, col])
        frames.append(frame)
    sw = pd.concat(frames).sort_index()
    sw['kp'] = sw.pop('kp10') / 10
    return add_solar_wind_features(sw).round(4)


def fit(X, y, train, val, seed):
    """A network with the saved model's settings (as in train.py)."""
    keras.utils.set_random_seed(seed)
    params = {k: v for k, v in HYPERPARAMETERS.items() if k not in ('batch_size', 'max_epochs')}
    model = build_model(**params, n_inputs=X.shape[1])
    model.fit(X[train], y[train], validation_data=(X[val], y[val]),
              epochs=HYPERPARAMETERS['max_epochs'], batch_size=HYPERPARAMETERS['batch_size'], verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-5)])
    return model


def proba(model, X):
    return model.predict(X, batch_size=4096, verbose=0).ravel()


def scaled(frame, columns, train):
    """The log-transformed inputs, scaled with a scaler fit on the training years."""
    X = model_inputs(frame)[columns].to_numpy()
    return StandardScaler().fit(X[train]).transform(X)


def precision_at_recall(y_true, score, recall):
    """Precision of the highest cut-off that still catches `recall` of the aurora hours."""
    for t in np.unique(score)[::-1]:
        said = score >= t
        if recall_score(y_true, said) >= recall:
            return precision_score(y_true, said)
    return y_true.mean()


def main():
    tf.config.set_visible_devices([], 'GPU')
    tf.config.experimental.enable_op_determinism()

    data = add_time_features(clean(pd.read_csv(ROOT / 'data' / 'aurora_hourly.csv.gz', parse_dates=['time'])))
    data = data.dropna(subset=FEATURES).reset_index(drop=True)
    year = data['time'].dt.year
    train, val, test = (year <= 2016).to_numpy(), year.between(2017, 2018).to_numpy(), (year >= 2019).to_numpy()
    y = data['aurora'].to_numpy()

    scaler = joblib.load(ROOT / 'model' / 'scaler.joblib')
    model = keras.models.load_model(ROOT / 'model' / 'aurora_ann.keras')
    threshold = json.loads((ROOT / 'model' / 'config.json').read_text())['threshold']
    X = scaler.transform(model_inputs(data))
    network = proba(model, X[test])
    recall = recall_score(y[test], network >= threshold)

    # 1. Simpler methods
    place_time_nets = [fit(scaled(data, PLACE_TIME, train), y, train, val, seed) for seed in SEEDS]
    X_place_time = scaled(data, PLACE_TIME, train)
    X_kp_lat = scaled(data, ['kp', 'mag_lat'], train)
    methods = {
        'This network': [network],
        'Same inputs, logistic regression': [LogisticRegression(max_iter=2000).fit(X[train], y[train]).predict_proba(X[test])[:, 1]],
        'Place, time of night and season only': [proba(m, X_place_time[test]) for m in place_time_nets],
        'Kp and magnetic latitude': [proba(fit(X_kp_lat, y, train, val, seed), X_kp_lat[test]) for seed in SEEDS],
        'Kp only': [data.loc[test, 'kp'].to_numpy()],
    }
    rows = [{'Method': name,
             'Precision': np.mean([precision_at_recall(y[test], s, recall) for s in scores]),
             'ROC-AUC': np.mean([roc_auc_score(y[test], s) for s in scores])} for name, scores in methods.items()]
    rows.append({'Method': 'A random guess', 'Precision': y[test].mean(), 'ROC-AUC': 0.5})
    print(f"1. Simpler methods: {test.sum():,} test hours, {y[test].mean():.1%} with aurora; "
          f"each method catches {recall:.1%} of the aurora hours (the network at its cut-off {threshold})")
    print(pd.DataFrame(rows).set_index('Method').round(3).to_string())

    # the test nights drawn again at random (a night runs from noon to noon UTC)
    night = (data.loc[test, 'time'] - pd.Timedelta(hours=12)).dt.date.to_numpy()
    nights = np.unique(night)
    rows_of = {n: np.flatnonzero(night == n) for n in nights}
    rng = np.random.default_rng(0)
    wins = 0
    for _ in range(300):
        rows_drawn = np.concatenate([rows_of[n] for n in rng.choice(nights, len(nights))])
        wins += roc_auc_score(y[test][rows_drawn], network[rows_drawn]) > roc_auc_score(y[test][rows_drawn], methods['Kp only'][0][rows_drawn])
    shuffled = y.copy()
    shuffled[train | val] = np.random.default_rng(0).permutation(y[train | val])
    noise = roc_auc_score(y[test], proba(fit(X, shuffled, train, val, 0), X[test]))
    print(f"The network beats Kp alone in {wins} of 300 redraws of the {len(nights)} test nights. "
          f"Trained on shuffled answers it scores {noise:.3f}.\n")

    # 2. Per camera
    tested = data[test].assign(predicted=network)
    cameras = tested.groupby('site_name').apply(lambda g: pd.Series({
        'Mag. lat': g['mag_lat'].iloc[0], 'Test hours': len(g),
        'ROC-AUC': roc_auc_score(g['aurora'], g['predicted']) if g['aurora'].nunique() == 2 else np.nan,
        'Aurora actual (%)': g['aurora'].mean() * 100, 'Predicted (%)': g['predicted'].mean() * 100,
    }), include_groups=False).sort_values('ROC-AUC', ascending=False)
    print('2. Per camera, saved network, test years')
    print(cameras.round(3).to_string())
    outside = add_time_features(clean(pd.read_csv(ROOT / 'data' / 'aurora_hourly.csv.gz', parse_dates=['time']),
                                      outside_area=True)).dropna(subset=FEATURES)
    outside = outside[outside['time'].dt.year >= 2019]
    outside = outside.assign(predicted=proba(model, scaler.transform(model_inputs(outside))))
    far = outside.groupby('site_name').apply(lambda g: pd.Series({
        'Mag. lat': g['mag_lat'].iloc[0], 'Test hours': len(g),
        'ROC-AUC': roc_auc_score(g['aurora'], g['predicted']) if g['aurora'].nunique() == 2 else np.nan,
        'Aurora actual (%)': g['aurora'].mean() * 100, 'Predicted (%)': g['predicted'].mean() * 100,
    }), include_groups=False)
    print('   Cameras outside the area (never trained on), test years')
    print(far.round(3).to_string(), '\n')

    # 3. How far ahead: the space weather inputs of each row replaced by the values k hours earlier
    omni = load_omni(range(year.min() - 1, year.max() + 1))
    delayed = {k: data.assign(**omni.reindex(pd.DatetimeIndex(data['time']) - pd.Timedelta(hours=k))[SPACE_WEATHER]
                              .set_axis(data.index).to_dict('series')) for k in DELAYS}
    ok = np.logical_and.reduce([d[SPACE_WEATHER].notna().all(axis=1).to_numpy() for d in delayed.values()])
    same = test & ok  # the same test hours for every delay
    rows = []
    for k, frame in delayed.items():
        has = frame[SPACE_WEATHER].notna().all(axis=1).to_numpy()
        Xk = scaled(frame.fillna(0), FEATURES, train & has)  # rows with gaps are never used
        retrained = [proba(fit(Xk, y, train & has, val & has, seed), Xk[same]) for seed in SEEDS]
        old_inputs = proba(model, scaler.transform(model_inputs(frame.fillna(0)))[same])
        rows.append({'Space weather is this old (hours)': k,
                     'Network retrained for that delay': np.mean([roc_auc_score(y[same], p) for p in retrained]),
                     'Saved network fed old inputs': roc_auc_score(y[same], old_inputs)})
    place_time = np.mean([roc_auc_score(y[same], proba(m, X_place_time[same])) for m in place_time_nets])
    print(f"3. How far ahead: the same {same.sum():,} test hours in every row; "
          f"place and time only: {place_time:.3f}")
    check = (delayed[0][SPACE_WEATHER] - data[SPACE_WEATHER]).abs().max().max()
    print(f"   (OMNI inputs at delay 0 differ from the dataset's by at most {check:.4f})")
    print(pd.DataFrame(rows).set_index('Space weather is this old (hours)').round(3).to_string())


if __name__ == '__main__':
    main()
