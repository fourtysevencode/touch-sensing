# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy", "pandas", "scikit-learn"]
# ///

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PINS = ["GPIO32", "GPIO33", "GPIO27", "GPIO14"]
GESTURES = ["anticlockwise", "clockwise"]
DATA_PATH = Path(__file__).resolve().parent.parent / "data.csv"


def resample_trial(recording, sample_times):
    recording = recording.sort_values("timestamp")
    readings = recording[PINS].replace(-1, np.nan)
    readings = readings.interpolate(limit_direction="both")
    readings = readings.rolling(5, center=True, min_periods=1).mean()
    if readings.isna().any().any():
        raise ValueError("A trial has no valid readings for at least one GPIO")

    return np.column_stack([
        np.interp(sample_times, recording["timestamp"], readings[pin])
        for pin in PINS
    ])


def temporal_features(recording):
    """Return named features describing sensor response order within a trial."""
    sample_times = np.linspace(0, 2, 41)
    sample_interval = sample_times[1] - sample_times[0]
    trace = resample_trial(recording, sample_times)

    # Use the opening 150 ms as an estimate of each sensor's baseline.
    centered = trace - np.median(trace[:4], axis=0)
    normalized = centered / np.maximum(centered.std(axis=0), 1)

    features = {}
    for i, j in combinations(range(len(PINS)), 2):
        x = normalized[:, i]
        y = normalized[:, j]
        pair = f"{PINS[i]}_{PINS[j]}"

        # Positive and negative signed areas describe opposite traversal directions.
        features[f"{pair}_signed_area"] = np.sum(x[:-1] * y[1:] - y[:-1] * x[1:])

        # Find the strongest correlation within +/- 750 ms.
        correlation = np.correlate(x - x.mean(), y - y.mean(), mode="full")
        midpoint = len(x) - 1
        lag = np.argmax(correlation[midpoint - 15:midpoint + 16]) - 15
        features[f"{pair}_correlation_lag_seconds"] = lag * sample_interval

        # Measure the relative timing of the strongest baseline-relative response.
        peak_lag = np.argmax(np.abs(x)) - np.argmax(np.abs(y))
        features[f"{pair}_peak_lag_seconds"] = peak_lag * sample_interval

    return features


def train_rotation(path=DATA_PATH):
    df = pd.read_csv(path)
    df["trial"] = (
        df["timestamp"].diff().lt(0) | df["gesture"].ne(df["gesture"].shift())
    ).cumsum()

    features = []
    labels = []
    for _, recording in df.groupby("trial", sort=True):
        gesture = recording["gesture"].iloc[0]
        if gesture in GESTURES:
            features.append(temporal_features(recording))
            labels.append(gesture)

    X = pd.DataFrame(features)
    y = np.array(labels)
    counts = pd.Series(y).value_counts().reindex(GESTURES, fill_value=0)
    print("Trials per gesture:\n", counts.to_string())
    if counts.min() < 8:
        raise ValueError("At least eight trials per rotation gesture are required")

    model = make_pipeline(StandardScaler(), LogisticRegression())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = cross_val_predict(model, X, y, cv=cv)
    print(f"\nFive-fold trial accuracy: {accuracy_score(y, predictions):.1%}")
    print(pd.DataFrame(confusion_matrix(y, predictions, labels=GESTURES),
                       index=GESTURES, columns=GESTURES))

    # Hold out the latest seven complete trials per class.
    test = np.zeros(len(y), dtype=bool)
    for gesture in GESTURES:
        test[np.flatnonzero(y == gesture)[-7:]] = True

    model.fit(X.loc[~test], y[~test])
    predictions = model.predict(X.loc[test])
    print(f"\nLatest-trial accuracy: {accuracy_score(y[test], predictions):.1%}")
    print(pd.DataFrame(confusion_matrix(y[test], predictions, labels=GESTURES),
                       index=GESTURES, columns=GESTURES))
    print("\nTop five features by absolute coefficient:")
    coefficients = model.named_steps["logisticregression"].coef_[0]
    print(pd.Series(np.abs(coefficients), index=X.columns).nlargest(5).to_string())

    return model.fit(X, y)


if __name__ == "__main__":
    train_rotation()
