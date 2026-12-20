import math
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PINS = ["GPIO32", "GPIO33", "GPIO27", "GPIO14"]
GESTURE_PAIRS = [("left", "right"), ("clockwise", "anticlockwise")]
GRAPH_DIR = Path(__file__).resolve().parent.parent / "docs" / "graphs"


def save_graph(fig, category, filename):
    directory = GRAPH_DIR / category
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{filename}.png"
    version = 2
    while path.exists():
        path = directory / f"{filename}_{version}.png"
        version += 1

    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def load_recordings():
    path = Path(__file__).resolve().parent.parent / "data.csv"

    df = pd.read_csv(
        path,
        skiprows=1,
        names=[
            "gesture", "timestamp",
            "GPIO32", "GPIO33", "GPIO27", "GPIO14"
        ]
    )

    # Preserve measurement validity for differential plots
    df["valid"] = df[PINS].ne(-1).all(axis=1)
    df[PINS] = df[PINS].replace(-1, float("nan"))

    df["trial"] = df["timestamp"].diff().lt(0).cumsum()
    return df


def smooth_recording(recording, smoothing_window):
    # Smooth each trial independently, preserving invalid readings as gaps.
    readings = recording[PINS]
    smoothed = readings.rolling(
        smoothing_window, center=True, min_periods=1
    ).mean().where(readings.notna())

    left = readings[["GPIO14", "GPIO27"]].mean(axis=1)
    right = readings[["GPIO32", "GPIO33"]].mean(axis=1)
    difference = (left - right).where(recording["valid"])
    difference = difference.rolling(
        smoothing_window, center=True, min_periods=1
    ).mean().where(difference.notna())

    # Centre the difference around its median
    difference -= difference.median()
    return smoothed, difference


def visualize(smoothing_window=5):
    df = load_recordings()

    colors = {
        "GPIO32": "green",
        "GPIO33": "red",
        "GPIO27": "blue",
        "GPIO14": "gold"
    }

    for gesture, gesture_data in df.groupby("gesture"):

        trials = list(gesture_data.groupby("trial"))
        trials_per_window = 6

        for start in range(0, len(trials), trials_per_window):

            batch = trials[start:start + trials_per_window]

            cols = 2
            rows = math.ceil(len(batch) / cols)

            fig = plt.figure(
                figsize=(15, 4.5 * rows),
                layout="constrained"
            )

            fig.canvas.manager.set_window_title(
                f"{gesture.upper()} recordings"
            )

            fig.suptitle(
                f"Gesture: {gesture.upper()}",
                fontsize=18,
                fontweight="bold"
            )

            grid = fig.add_gridspec(rows, cols)

            for i, (trial, recording) in enumerate(batch):

                cell = grid[i // cols, i % cols].subgridspec(
                    2, 1,
                    height_ratios=[2, 1]
                )

                ax = fig.add_subplot(cell[0])
                diff_ax = fig.add_subplot(cell[1], sharex=ax)

                smoothed, difference = smooth_recording(recording, smoothing_window)

                for gpio, color in colors.items():
                    ax.plot(
                        recording["timestamp"],
                        smoothed[gpio],
                        label=gpio,
                        color=color
                    )

                ax.set_title(f"Trial {start + i + 1}")
                ax.set_ylabel("Sensor reading")
                ax.legend(fontsize=8, ncol=4)
                ax.grid(alpha=0.3)
                ax.tick_params(labelbottom=False)

                diff_ax.plot(
                    recording["timestamp"],
                    difference,
                    color="purple"
                )

                diff_ax.axhline(
                    0, color="gray", linestyle="--"
                )

                diff_ax.set_ylabel("L - R")
                diff_ax.set_xlabel("Time (seconds)")
                diff_ax.grid(alpha=0.3)

            comparison = next(
                ("-vs-".join(pair) for pair in GESTURE_PAIRS if gesture in pair),
                gesture
            )
            save_graph(
                fig,
                gesture,
                f"{comparison}_{gesture}-{len(batch)}-trials_"
                f"trials-{start + 1}-to-{start + len(batch)}"
            )

    plt.show()

if __name__ == "__main__":
    visualize()
