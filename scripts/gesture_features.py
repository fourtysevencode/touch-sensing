"""Shared preprocessing and feature extraction for training and inference."""

from itertools import combinations

import numpy as np

PINS = ["GPIO32", "GPIO33", "GPIO27", "GPIO14"]
SAMPLE_TIMES = np.linspace(0, 2, 41)


def normalize_trial(recording):
    recording = recording.sort_values("timestamp")
    readings = recording[PINS].replace(-1, np.nan)
    readings = readings.interpolate(limit_direction="both")
    readings = readings.rolling(5, center=True, min_periods=1).mean()
    if readings.isna().any().any():
        raise ValueError("Trial has an electrode without valid readings")

    trace = np.column_stack([
        np.interp(SAMPLE_TIMES, recording["timestamp"], readings[pin])
        for pin in PINS
    ])
    centered = trace - np.median(trace[:4], axis=0)
    return centered / np.maximum(centered.std(axis=0), 1)


def pair_features(x, y, name):
    interval = SAMPLE_TIMES[1] - SAMPLE_TIMES[0]
    signed_area = np.sum(x[:-1] * y[1:] - y[:-1] * x[1:])
    correlation = np.correlate(x - x.mean(), y - y.mean(), mode="full")
    midpoint = len(x) - 1
    window = correlation[midpoint - 15:midpoint + 16]
    lag = np.argmax(window) - 15 if np.any(window) else 0
    peak_lag = np.argmax(np.abs(x)) - np.argmax(np.abs(y))
    return {
        f"{name}_signed_area": signed_area,
        f"{name}_correlation_lag_seconds": lag * interval,
        f"{name}_peak_lag_seconds": peak_lag * interval,
    }


def extract_features(recording):
    z = normalize_trial(recording)
    temporal = {}
    for i, j in combinations(range(len(PINS)), 2):
        temporal.update(pair_features(z[:, i], z[:, j], f"{PINS[i]}_{PINS[j]}"))

    dx = (z[:, 2] + z[:, 3] - z[:, 0] - z[:, 1]) / 2
    dy = (z[:, 3] + z[:, 0] - z[:, 2] - z[:, 1]) / 2
    differential = pair_features(dx, dy, "xy")
    for i in range(0, len(SAMPLE_TIMES), 4):
        differential[f"dx_{i}"] = dx[i]
        differential[f"dy_{i}"] = dy[i]
    return temporal, differential
