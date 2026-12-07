"""Read the author snapshot and render the observations from full-scale runs."""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from snapshot import AUTHOR, read_author_snapshot


N = 5000
NE = 4000
DT = 0.1
TARGET = 19
FIG1_AFTER_START_MS = 210000
FIG1_AFTER_WIDTH_MS = 100
ORANGE = "#e87824"


def prepare_snapshot(output):
    output.mkdir(parents=True, exist_ok=True)
    weights, members = read_author_snapshot()
    assert weights.shape == (N, N) and members.shape == (300, 20)
    assert np.all(np.isfinite(weights)) and weights.min() >= 0
    # The C-order HDF5 view is [post, pre]. Its bytes are [pre, post] in Julia.
    assert weights[:NE, NE:].max() > 40 and weights[NE:, :NE].max() < 2
    weights.astype("<f8", copy=False).tofile(output / "weights.bin")
    members.astype("<i8", copy=False).tofile(output / "members.bin")


def read_spikes(run, name):
    events = np.fromfile(run / f"{name}_spikes.bin", dtype="<i4").reshape(-1, 2)
    assert np.all((1 <= events[:, 1]) & (events[:, 1] <= N))
    assert np.all(np.diff(events[:, 0]) >= 0)
    return events[:, 0] * DT, events[:, 1] - 1


def backend(run):
    with (run / "run.log").open(encoding="utf-8") as log:
        return "Python" if log.readline().startswith("backend=Python") else "Julia"


def timebar(ax, length, label):
    from matplotlib.font_manager import FontProperties

    bar = AnchoredSizeBar(
        ax.transData, length, label, "lower left", pad=0.04, borderpad=0,
        sep=4, frameon=False, fontproperties=FontProperties(size=9),
        bbox_to_anchor=(0, -0.13), bbox_transform=ax.transAxes,
    )
    ax.add_artist(bar)


def raster_axis(ax, left, right, height):
    ax.set(xlim=(left, right), ylim=(height, 0), xticks=[], yticks=[])
    ax.set_box_aspect(1)


def save(fig, run, stem, metrics, output=None):
    png = run / f"{stem}.png" if output is None else output
    fig.savefig(png, dpi=250, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    if output is None:
        (run / f"{stem}_metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def fig1(run):
    times, cells = read_spikes(run, "fig1")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.5), layout="constrained")
    metrics = {"neurons": N, "excitatory": NE, "simulation_backend": backend(run)}
    binned = np.fromfile(run / "fig1_bins.bin", dtype="<i8") / (NE * 0.1)
    if len(binned) != 2120:
        raise ValueError("Expected bins for the full 212-second Fig. 1c protocol")
    sig = np.flatnonzero(binned[100:] >= 10.0)
    metrics["first_100ms_bin_above_10_hz_s_after_training_start"] = (
        float(sig[0] / 10) if len(sig) else None
    )
    metrics["mean_hz_in_last_10s_of_training"] = float(binned[2000:2100].mean())
    after_end = FIG1_AFTER_START_MS + FIG1_AFTER_WIDTH_MS
    windows = (("Before", 6000, 10000, 1000, "1 s"),
               ("After", FIG1_AFTER_START_MS, after_end, 25, "25 ms"))
    for ax, (label, start, end, bar, bar_label) in zip(axes, windows):
        mask = (cells < NE) & (times >= start) & (times < end)
        ax.scatter(times[mask] - start, cells[mask], s=0.18, color="black", linewidths=0)
        raster_axis(ax, 0, end - start, NE)
        ax.set_title(label, fontsize=11)
        timebar(ax, bar, bar_label)
        series = np.histogram(times[mask], np.arange(start, end + 1))[0]
        spectrum = np.abs(np.fft.rfft(series - series.mean())) ** 2
        frequencies = np.fft.rfftfreq(len(series), d=0.001)
        band = (frequencies >= 20) & (frequencies <= 200)
        strongest_bin = int(np.argmax(np.convolve(series, np.ones(10), "valid")))
        strongest_start = start + strongest_bin
        burst = mask & (times >= strongest_start) & (times < strongest_start + 10)
        metrics[label.lower()] = dict(
            window_ms=end - start,
            spikes=int(mask.sum()),
            rates_hz=float(mask.sum() / (NE * (end - start) / 1000)),
            dominant_frequency_hz=float(frequencies[band][np.argmax(spectrum[band])]),
            dominant_frequency_power_share=float(spectrum[band].max() / max(spectrum[band].sum(), 1e-12)),
            peak_1ms_to_mean=float(series.max() / max(series.mean(), 1e-12)),
            peak_10ms_neuron_fraction=float(np.unique(cells[burst]).size / NE),
            active_neuron_fraction=float(np.unique(cells[mask]).size / NE),
        )
    axes[0].set_ylabel("Neuron")
    save(fig, run, "figure_1c", metrics)


def graph_layout(groups):
    rng = np.random.default_rng(422)
    chosen = []
    owner = []
    for index, group in enumerate(groups[:3]):
        accepted = rng.choice(np.setdiff1d(group, chosen), 50, replace=False)
        chosen.extend(accepted.tolist())
        owner.extend([index] * len(accepted))
    nodes = np.array(chosen)
    centers = np.array([[0.34, -0.20], [-0.28, -0.13], [-0.04, 0.30]])
    angle = rng.uniform(0, 2 * np.pi, len(nodes))
    radius = np.sqrt(rng.random(len(nodes))) * 0.83
    positions = centers[owner] + radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    positions /= np.linalg.norm(positions, axis=1).max()
    return nodes, positions


def draw_graph(ax, positions, weights, target, strong_threshold):
    for selector, color, alpha, width in (
        ((weights > 0) & (weights <= strong_threshold), "#5b5b5b", 0.20, 0.27),
        (weights > strong_threshold, ORANGE, 0.29, 0.31),
    ):
        pre, post = np.where(selector)
        segments = np.stack((positions[pre], positions[post]), axis=1)
        ax.add_collection(LineCollection(segments, colors=color, alpha=alpha, linewidths=width))
    ax.scatter(*positions.T, marker="^", s=6, color=np.where(target, ORANGE, "#161616"), linewidths=0)
    ax.set(xlim=(-1.07, 1.07), ylim=(-1.07, 1.07), aspect="equal")
    ax.axis("off")


def draw_probe(raster, rate, run, condition, groups, flip, dot_area):
    times, neurons = read_spikes(run, condition)
    times = (times - 10000) / 1000
    visible = (times >= 0) & (times < 4) & (neurons < NE)
    times = times[visible]
    neurons = neurons[visible]
    edges = np.linspace(0, 4, 201)
    centers = (edges[:-1] + edges[1:]) / 2
    curves = []
    offset = 0
    for group in groups:
        row_by_id = np.full(NE, -1)
        row_by_id[group] = np.arange(len(group)) + offset
        rows = row_by_id[neurons]
        show = rows >= 0
        raster.scatter(times[show], rows[show], s=dot_area, color="black", linewidths=0)
        counts = np.histogram(times[show], bins=edges)[0]
        hz = counts / (0.02 * len(group))
        curves.append(np.convolve(np.pad(hz, 1, mode="edge"), np.ones(3) / 3, "valid"))
        offset += len(group)

    raster_axis(raster, 0, 4, offset)
    for start, stop, label, color in (
        (0.0, 0.75, "Spontaneous", "#555555"), (0.75, 1, "Evoked", ORANGE)
    ):
        raster.plot([start, stop], [-0.02, -0.02], color=color, linewidth=2.2,
                    transform=raster.transAxes, clip_on=False, solid_capstyle="butt")
        raster.text((start + stop) / 2, -0.053, label, color=color, ha="center", va="top",
                    transform=raster.transAxes, fontsize=9)
    curves = np.asarray(curves)
    rate.plot(centers, curves.T, color="#777777", linewidth=0.6)
    rate.set(xlim=(0, 4), xticks=[], yticks=[])
    rate.spines[["top", "left", "right", "bottom"]].set_visible(False)
    if flip:
        rate.plot([-0.095, -0.095], [0, 50], color="black", linewidth=1, clip_on=False)
        rate.text(-0.16, 25, "50 Hz", rotation=90, va="center", ha="right", fontsize=8)
    else:
        rate.set_ylabel("Rate")
        transform = rate.get_xaxis_transform()
        rate.plot([0, 1], [-0.13, -0.13], color="black", linewidth=1,
                  transform=transform, clip_on=False)
        rate.text(0.5, -0.19, "1 s", ha="center", va="top", fontsize=9, transform=transform)
    # Keep the rate smoothing window clear of the probe boundary.
    spontaneous = curves[:, centers < 2.9]
    evoked = curves[TARGET, centers >= 3]
    return dict(
        visible_spikes=len(times),
        spontaneous_global_e_hz=float((times < 3).sum() / (3 * NE)),
        spontaneous_peak_assembly_hz=float(spontaneous.max()),
        spontaneous_assemblies_over_20hz=int((spontaneous.max(axis=1) >= 20).sum()),
        target_evoked_mean_hz=float(evoked.mean()),
        target_evoked_peak_hz=float(evoked.max()),
    ), float(curves.max())


def fig2(run, *, raster_dot_area=0.15, output=None):
    if not np.isfinite(raster_dot_area) or raster_dot_area <= 0:
        raise ValueError("The Fig. 2d marker area must be positive and finite")
    members = np.fromfile(run / "members.bin", dtype="<i8").reshape(300, 20).T
    groups = [row[row > 0] - 1 for row in members]
    trained = run / "trained_weights.bin"
    if trained.exists():
        weight = np.memmap(trained, mode="r", dtype="<f8", shape=(N, N)).T[:NE, :NE]
        initial = 2.76
        source = f"{backend(run)} training"
    else:
        with h5py.File(AUTHOR, "r") as archive:
            weight = archive["data/weights"][:NE, :NE].T
        initial = 2.86
        source = "author snapshot"
    member_mask = np.zeros((NE, 20), np.uint8)
    for index, ids in enumerate(groups):
        member_mask[ids, index] = 1
    shared = member_mask @ member_mask.T > 0
    existing = weight > 0
    within = float(weight[existing & shared].mean())
    between = float(weight[existing & ~shared].mean())

    nodes, positions = graph_layout(groups)
    after = weight[np.ix_(nodes, nodes)]
    before = (after > 0) * initial
    threshold = 10.7
    fig, axes = plt.subplots(
        3, 2, figsize=(6.4, 7.4), gridspec_kw={"height_ratios": [1, 1, 0.24]},
        layout="constrained",
    )
    metrics = {
        "neurons": N, "excitatory": NE, "simulation_backend": backend(run), "weight_source": source,
        "assembly_membership_rows": sum(map(len, groups)),
        "within_assembly_pF": within, "nonshared_assembly_pF": between,
        "within_to_nonshared_ratio": within / between,
        "sampled_neurons": len(nodes), "sampled_edges": int((after > 0).sum()),
        "display_strong_threshold_pF": threshold, "strong_edges_after": int((after > threshold).sum()),
    }
    limits = []
    for column, condition in enumerate(("before", "after")):
        axes[0, column].set_title(condition.title(), fontsize=11)
        draw_graph(axes[0, column], positions, (before, after)[column],
                   np.isin(nodes, groups[0]), threshold)
        metrics[condition], limit = draw_probe(
            axes[1, column], axes[2, column], run, condition, groups, column == 1,
            raster_dot_area,
        )
        limits.append(limit)
    axes[0, 1].text(0.82, 0.98, "Strong", color=ORANGE, fontsize=9,
                    transform=axes[0, 1].transAxes)
    axes[0, 1].text(0.82, 0.91, "Weak", color="#555555", fontsize=9,
                    transform=axes[0, 1].transAxes)
    axes[1, 0].set_ylabel("Neuron")
    for row, letter in enumerate("cde"):
        axes[row, 0].text(-0.08, 1.02, letter, fontsize=13, weight="bold",
                          transform=axes[row, 0].transAxes)
    for ax in axes[2]:
        ax.set_ylim(0, 1.08 * max(50, *limits))
    save(fig, run, "figure_2cde", metrics, output)


def fig6_members(run, name):
    table = np.fromfile(run / f"{name}_members.bin", dtype="<i8").reshape(-1, 20).T
    if not np.all((table == -1) | ((table >= 1) & (table <= NE))):
        raise ValueError(f"Invalid {name} assembly membership")
    groups = [row[row > 0] - 1 for row in table]
    if any(not len(ids) or len(ids) != np.unique(ids).size for ids in groups):
        raise ValueError(f"Empty or repeated members within a {name} assembly")
    return groups


def fig6_raster(ax, times, cells, groups, width_s, dot_area, weights):
    row_count = sum(map(len, groups))
    time_bins = np.linspace(0, width_s, round(width_s / 0.02) + 1)
    peaks = []
    bouts = []
    weight_means = []
    offset = 0
    for ids in groups:
        row_by_id = np.full(NE, -1)
        row_by_id[ids] = np.arange(len(ids)) + offset
        rows = row_by_id[cells]
        selected = rows >= 0
        ax.scatter(times[selected], rows[selected], s=dot_area, color="black", linewidths=0)
        spikes_per_bin = np.histogram(times[selected], bins=time_bins)[0]
        rate = spikes_per_bin / (0.02 * len(ids))
        smoothed = np.convolve(np.pad(rate, 1, mode="edge"), np.ones(3) / 3, "valid")
        peaks.append(float(smoothed.max()))
        changes = np.flatnonzero(np.diff(np.r_[False, smoothed >= 20, False]))
        bouts.append((changes.reshape(-1, 2) * 20).tolist())
        existing = weights[np.ix_(ids, ids)]
        weight_means.append(float(existing[existing > 0].mean()))
        offset += len(ids)
    raster_axis(ax, 0, width_s, row_count)
    return {
        "assembly_rows": row_count,
        "assembly_peak_hz": peaks,
        "assemblies_at_or_above_20_hz": sum(peak >= 20.0 for peak in peaks),
        "strongest_assembly_peak_hz": max(peaks),
        "assembly_bouts_at_or_above_20_hz_ms": bouts,
        "group_mean_existing_ee_pF": weight_means,
        "mean_existing_within_assembly_ee_pF": float(np.mean(weight_means)),
    }


def fig6(run, panel, *, raster_dot_area=0.45, output=None):
    if not np.isfinite(raster_dot_area) or raster_dot_area <= 0:
        raise ValueError("The marker area must be positive and finite")
    if (run / "status.txt").read_text().strip() != "PASS":
        raise ValueError("Expected a completed Fig. 6 simulation")
    windows = np.loadtxt(run / "windows.tsv", dtype=int, ndmin=2)
    full_run = len(windows) == 2
    expected_windows = [[6500, 10000], [6410000, 6413500]] if full_run else [[6500, 10000]]
    if not np.array_equal(windows, expected_windows) or (panel == "c" and not full_run):
        raise ValueError("The selected panel requires the full observation window and protocol")
    stimuli_file = run / "stimuli.tsv"
    if full_run:
        stimuli = np.loadtxt(stimuli_file, ndmin=2)
        starts = np.arange(10000, 6410000, 4000)
        expected = np.column_stack((np.tile(np.arange(1, 21), 80), starts,
                                    starts + 1000, np.full(len(starts), 8.0)))
        if not np.array_equal(stimuli, expected):
            raise ValueError("Expected 80 complete rounds of 20 new stimuli")
    elif stimuli_file.read_bytes().strip():
        raise ValueError("Expected a spontaneous-only Fig. 6b simulation")
    counts = np.fromfile(run / "remap_counts.bin", dtype="<i8")
    bins = np.fromfile(run / "remap_bins.bin", dtype="<i8")
    if counts.shape != (N,) or bins.size != windows[-1, 1] // 100 or bins.sum() != counts[:NE].sum():
        raise ValueError("Incomplete full-scale counts")

    start, stop = windows[1 if panel == "c" else 0]
    times, cells = read_spikes(run, "remap")
    mask = (times >= start) & (times < stop) & (cells < NE)
    if not mask.any():
        raise ValueError("No excitatory spikes were recorded for this panel")
    seconds = (times[mask] - start) / 1000
    cells = cells[mask]
    if panel == "c":
        weights = np.memmap(run / "retrained_weights.bin", mode="r", dtype="<f8", shape=(N, N)).T
    else:
        with h5py.File(AUTHOR, "r") as archive:
            weights = archive["data/weights"][:NE, :NE].T

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.7), layout="constrained")
    fig.suptitle("Before retraining" if panel == "b" else "After retraining", fontsize=12)
    axes[0].text(-0.10, 1.05, panel, transform=axes[0].transAxes, fontsize=13, weight="bold")
    axes[0].set_ylabel("Neuron")
    timebar(axes[0], 1, "1 s")
    metrics = {
        "neurons": N, "excitatory": NE, "simulation_backend": backend(run),
        "panel": panel, "window_ms": [int(start), int(stop)],
        "unique_excitatory_spike_events": len(cells), "raster_dot_area_pt2": raster_dot_area,
    }
    for ax, name in zip(axes, ("old", "new")):
        ax.set_title(f"{name.title()} assemblies", fontsize=11)
        metrics[name] = fig6_raster(
            ax, seconds, cells, fig6_members(run, name), (stop - start) / 1000,
            raster_dot_area, weights,
        )
    save(fig, run, f"figure_6{panel}", metrics, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "fig1", "fig2", "fig6b", "fig6c"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--raster-dot-area", type=float, help="Fig. 2d or 6 marker area in pt²")
    parser.add_argument("--output", type=Path, help="Export Fig. 2c–e or 6 to this PNG")
    args = parser.parse_args()
    if args.mode == "fig2":
        dot_area = 0.15 if args.raster_dot_area is None else args.raster_dot_area
        fig2(args.directory, raster_dot_area=dot_area, output=args.output)
    elif args.mode in ("fig6b", "fig6c"):
        dot_area = 0.45 if args.raster_dot_area is None else args.raster_dot_area
        fig6(args.directory, args.mode[-1], raster_dot_area=dot_area, output=args.output)
    else:
        if args.raster_dot_area is not None or args.output is not None:
            parser.error("--raster-dot-area and --output apply to fig2, fig6b and fig6c")
        {"prepare": prepare_snapshot, "fig1": fig1}[args.mode](args.directory)
