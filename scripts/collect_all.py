from collect import ALLOWED_GESTURES, collect, ser


def main():
    try:
        for gesture in ALLOWED_GESTURES:
            collect(gesture)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
