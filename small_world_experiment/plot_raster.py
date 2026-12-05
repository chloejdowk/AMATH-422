"""Plot the first two seconds of round six from a recorded spike trace."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from train import CYCLE_STEPS


def plot_raster(trace, destination, reference):
    with np.load(trace) as run:
        if trace != reference:
            with np.load(reference) as archived:
                for key in ("src", "dst", "groups", "pre", "after_round", "after_rest", "rates_hz",
                            "train_spikes_exc", "stimulus_counts"):
                    np.testing.assert_array_equal(run[key], archived[key], err_msg=key)
        events, neurons = run["spike_step"], run["spike_neuron"]
        dt = float(run["spike_dt_ms"])
        n_exc = int(run["n_exc"])
        if int(run["seed"]) != 425 or int(run["repeats"]) != 6 or len(events) != len(neurons):
            raise ValueError("Expected a six-round seed-425 spike trace")
    n_total = n_exc + n_exc // 4
    start = 5 * CYCLE_STEPS
    stop = start + round(2000 / dt)
    left, right = np.searchsorted(events, [start, stop])
    time_ms = (events[left:right] - start) * dt
    neuron_id = neurons[left:right] + 1
    if not len(time_ms) or np.any((neuron_id < 1) | (neuron_id > n_total)):
        raise ValueError("Missing or invalid spike events in the plotting interval")

    style = {
        "font.family": "DejaVu Sans", "font.size": 13, "axes.linewidth": .9,
        "axes.labelsize": 14, "xtick.major.width": .85, "ytick.major.width": .85,
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(6, 6), facecolor="white")
        fig.subplots_adjust(left=.192, right=.943, bottom=.147, top=.953)
        ax.scatter(time_ms, neuron_id, s=.34, c="black", marker="o", linewidths=0)
        ax.set(xlim=(0, 2000), ylim=(0, n_total), xlabel="Time (ms)", ylabel="Neuron")
        ax.xaxis.set_major_locator(MultipleLocator(500))
        ax.yaxis.set_major_locator(MultipleLocator(125))
        ax.tick_params(direction="out", length=4, colors="black")
        fig.savefig(destination, dpi=240, facecolor="white")
        plt.close(fig)
    print(f"{destination} ({len(time_ms):,} spikes)")
