import pandas
import numpy
import time
from get_capacitance import get_capacitance
from pathlib import Path

path = Path(__file__).resolve().parent.parent / "data.csv"

import serial

ser = serial.Serial(
    "/dev/cu.usbserial-0001",
    115200,
    timeout=1
)

time.sleep(2)

ALLOWED_GESTURES = ["right", "left", "clockwise", "anticlockwise"]

def collect(gesture, duration=2):

    if gesture not in ALLOWED_GESTURES:
        raise ValueError(
            f"Invalid gesture ({gesture}). Choose from: {ALLOWED_GESTURES}"
        )

    print(f"recording {gesture}\nGet Ready! (recording time is {duration})")
    print("Starting in\n3")
    time.sleep(1)
    print("2")
    time.sleep(1)
    print("1")
    time.sleep(1)

    print(f"Perform {gesture.lower()}")
    capacitance_df = get_capacitance(ser, duration)

    capacitance_df.insert(loc=0, column='gesture', value=gesture.lower())
    capacitance_df.to_csv(
        path,
        mode="a",
        header=not path.exists() or path.stat().st_size == 0,
        index=False
    )

    print("Recording complete!")
    return capacitance_df

if __name__ == "__main__":
    try:
        df = collect("clockwise")
        print(df)
    finally:
        ser.close()

