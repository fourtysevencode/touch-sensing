from machine import Pin, TouchPad
import time

pads = {
    32: TouchPad(Pin(32)),
    33: TouchPad(Pin(33)),
    27: TouchPad(Pin(27)),
    14: TouchPad(Pin(14))
}

def safe_read(pad):
    try:
        return pad.read()
    except ValueError:
        return -1

while True:
    print("\t".join(
        f"GPIO{pin}:{safe_read(pad)}"
        for pin, pad in pads.items()
    ))

    time.sleep_ms(50)