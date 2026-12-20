import matplotlib.pyplot as plt

from visualize import GESTURE_PAIRS, PINS, load_recordings, save_graph, smooth_recording


def visualize_combined(smoothing_window=5):
    df = load_recordings()
    for pair in GESTURE_PAIRS:
        title = f"{pair[0].title()} vs {pair[1].title()}"
        fig = plt.figure(figsize=(12, 9), layout="constrained")
        fig.canvas.manager.set_window_title(title)
        fig.suptitle(title, fontsize=18, fontweight="bold")
        grid = fig.add_gridspec(3, 2)

        axes = {}
        for i, gpio in enumerate(PINS):
            ax = fig.add_subplot(grid[i // 2, i % 2])
            ax.set_title(gpio)
            ax.set_ylabel("Sensor reading")
            axes[gpio] = ax

        diff_ax = fig.add_subplot(grid[2, :])
        diff_ax.set_title("Differential response")
        diff_ax.set_ylabel("L - R")
        diff_ax.axhline(0, color="gray", linestyle="--")

        trial_counts = {}
        for gesture, color in zip(pair, ("tab:blue", "tab:orange")):
            trials = df[df["gesture"] == gesture].groupby("trial")
            trial_counts[gesture] = trials.ngroups
            for i, (_, recording) in enumerate(trials):
                smoothed, difference = smooth_recording(recording, smoothing_window)
                label = gesture.title() if i == 0 else None

                for gpio, ax in axes.items():
                    ax.plot(recording["timestamp"], smoothed[gpio],
                            color=color, alpha=0.6, label=label)

                diff_ax.plot(recording["timestamp"], difference,
                             color=color, alpha=0.6, label=label)

        for ax in [*axes.values(), diff_ax]:
            ax.set_xlabel("Time (seconds)")
            ax.grid(alpha=0.3)
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels)

        counts = "_".join(f"{gesture}-{trial_counts[gesture]}-trials" for gesture in pair)
        comparison = "-vs-".join(pair)
        save_graph(fig, comparison, f"{comparison}_{counts}")

    plt.show()


if __name__ == "__main__":
    visualize_combined()
