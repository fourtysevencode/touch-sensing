import pandas as pd
import time
import re

def get_capacitance(ser, duration=2):
    data = []
    ser.reset_input_buffer()
    start = time.monotonic()

    while time.monotonic() - start < duration:
        line = ser.readline().decode("utf-8", errors="ignore")

        values = dict(re.findall(r"GPIO(\d+):\s*(-?\d+)", line))

        if all(pin in values for pin in ["32", "33", "27", "14"]):
            data.append({
                "timestamp": time.monotonic() - start,
                "GPIO32": int(values["32"]),
                "GPIO33": int(values["33"]),
                "GPIO27": int(values["27"]),
                "GPIO14": int(values["14"])
            })

    return pd.DataFrame(data)
