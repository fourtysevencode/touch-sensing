import argparse
import pickle
from pathlib import Path
import time

import pandas as pd

from gesture_features import PINS, extract_features
from get_capacitance import get_capacitance


MODEL_PATH = Path(__file__).resolve().parent.parent / "model.pkl"


def predict_gesture(model, recording):
    if len(recording) < 2:
        raise ValueError("A recording needs at least two sensor samples")
    missing = {"timestamp", *PINS}.difference(recording.columns)
    if missing:
        raise ValueError(f"Missing recording columns: {sorted(missing)}")

    temporal, differential = extract_features(recording)
    features = pd.DataFrame([{**temporal, **differential}])
    features = features.loc[:, model.feature_names_in_]
    gesture = model.predict(features)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities[list(model.classes_).index(gesture)]
    return gesture, confidence


def print_prediction(model, recording, prefix=""):
    gesture, confidence = predict_gesture(model, recording)
    result = f"{prefix}{gesture}"
    if confidence is not None:
        result += f" (estimated probability: {confidence:.1%})"
    print(result)


def read_csv_trials(path):
    data = pd.read_csv(path)
    if data.empty or "timestamp" not in data:
        raise ValueError("CSV must contain timestamped sensor samples")
    boundaries = data["timestamp"].diff().lt(0)
    if "gesture" in data:
        boundaries |= data["gesture"].ne(data["gesture"].shift())
    return [recording for _, recording in data.groupby(boundaries.cumsum())]


def infer_csv(model, path):
    for i, recording in enumerate(read_csv_trials(path), start=1):
        prefix = f"Trial {i}: "
        if "gesture" in recording:
            prefix += f"actual={recording['gesture'].iloc[0]}, predicted="
        print_prediction(model, recording, prefix)


def infer_live(model, port, once):
    import serial

    with serial.Serial(port, 115200, timeout=0.1) as ser:
        time.sleep(2)
        print("Connected. Perform one gesture during each two-second recording.")
        while True:
            input("Press Enter when ready (Ctrl+C to quit)...")
            print("Perform gesture now.")
            recording = get_capacitance(ser, duration=2)
            try:
                print_prediction(model, recording, "Predicted gesture: ")
            except ValueError as error:
                print(f"Unable to classify recording: {error}")
            if once:
                break


def main():
    parser = argparse.ArgumentParser(description="Predict capacitive gestures using model.pkl.")
    parser.add_argument("--port", default="/dev/cu.usbserial-0001", help="ESP32 serial port")
    parser.add_argument("--csv", type=Path, help="Predict trials from an existing CSV instead of the ESP32")
    parser.add_argument("--once", action="store_true", help="Capture only one live recording in terminal mode")
    parser.add_argument("--cli", action="store_true", help="Use terminal inference instead of the GUI")
    args = parser.parse_args()

    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    if not args.cli:
        from infer_gui import launch_gui

        launch_gui(model, args.port, args.csv, predict_gesture, read_csv_trials)
    elif args.csv:
        infer_csv(model, args.csv)
    else:
        try:
            infer_live(model, args.port, args.once)
        except (KeyboardInterrupt, EOFError):
            print("\nInference stopped.")


if __name__ == "__main__":
    main()
