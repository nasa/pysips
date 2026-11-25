"""Optional plots of fitting history and already-pooled sampling counts."""

from pathlib import Path

import matplotlib
import numpy as np

def plot_history(history: dict, destination: Path) -> None:
    """Plot the latest recorded draw, never resampling the updated final prior."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    entries = history["iterations"]
    iterations = [entry["iteration"] for entry in entries]
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    try:
        axes[0].plot(iterations, [entry["kl"] for entry in entries])
        axes[0].set_title("KL(sampled || target)")
        axes[1].plot(iterations, [entry["sampled_tail_mass"] for entry in entries],
                     label="sampled")
        axes[1].plot(iterations, [entry["target_tail_mass"] for entry in entries],
                     linestyle="--", label="target")
        axes[1].set_title("Tail probability")
        axes[1].legend()
        axes[2].plot(iterations, [entry["max_log_z_change"] for entry in entries])
        axes[2].set_title("Maximum log-Z update")
        axes[3].plot(iterations, [entry["tail_slope"] for entry in entries])
        axes[3].set_title("Anchored linear tail slope")
        sizes = sorted(history["target"])
        indices = np.unique(np.linspace(0, len(sizes) - 1, min(10, len(sizes))).astype(int))
        for index in indices:
            size = sizes[index]
            axes[4].plot(iterations, [entry["log_z_k"][size] for entry in entries],
                         label=f"k={size}")
        axes[4].set_title("Log-Z trajectories (after each update)")
        axes[4].legend(fontsize="small", ncol=2)
        latest = entries[-1]
        counts = latest["size_counts"]
        axes[5].plot(sizes, [counts.get(k, 0) / latest["sample_size"] for k in sizes],
                     label="sampled")
        axes[5].plot(sizes, [history["target"][k] for k in sizes],
                     linestyle="--", label="target")
        axes[5].set_title(f"Iteration {latest['iteration']} draw (before its Z update)")
        axes[5].set_xlabel("Tree node count")
        axes[5].set_ylabel("Probability")
        axes[5].legend()
        for axis in axes[:5]:
            axis.set_xlabel("Iteration")
        figure.tight_layout()
        temporary = destination.with_suffix(".png.tmp")
        try:
            figure.savefig(temporary, format="png", dpi=120)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        plt.close(figure)
