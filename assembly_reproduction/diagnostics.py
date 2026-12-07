"""Validate assembly activity and weights across the full-scale simulation runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from figures import FIG1_AFTER_START_MS, FIG1_AFTER_WIDTH_MS, N, NE, read_spikes
from snapshot import read_author_snapshot


def require_complete(run):
    if (run / "status.txt").read_text().strip() != "PASS":
        raise ValueError(f"Simulation is incomplete: {run}")


def fig1_groups(run, membership_file):
    require_complete(run)
    times, cells = read_spikes(run, "fig1")
    members = np.fromfile(membership_file, dtype="<i8").reshape(300, 20).T
    if not np.all((members == -1) | ((members > 0) & (members <= NE))):
        raise ValueError("Invalid Figure 1 membership IDs")
    start = FIG1_AFTER_START_MS
    late = (times >= start) & (times < start + FIG1_AFTER_WIDTH_MS)
    rate = np.bincount(cells[late], minlength=N) / (FIG1_AFTER_WIDTH_MS / 1000)
    active = rate[:NE] > 0
    group_shares = []
    for index, row in enumerate(members, start=1):
        group = row[row > 0] - 1
        group_shares.append({
            "assembly": index,
            "members": len(group),
            "active_members": int(active[group].sum()),
            "spike_share": float(rate[group].sum() / max(rate[:NE].sum(), 1e-12)),
        })
    bins = np.fromfile(run / "fig1_bins.bin", dtype="<i8") / (NE * 0.1)
    if len(bins) != 2120:
        raise ValueError("Missing 100 ms population counts for the 212-second protocol")
    onset = np.flatnonzero(bins[100:] >= 10.0)
    first_high_bin = int(onset[0]) if len(onset) else None
    cue = None
    if first_high_bin is not None and first_high_bin < 2000 and first_high_bin % 40 < 10:
        cue = first_high_bin // 40 % 20 + 1
    report = {
        "late_2s_active_excitatory_neurons": int(np.unique(
            cells[(cells < NE) & (times >= start) & (times < start + 2000)]
        ).size),
        "post_window_duration_ms": FIG1_AFTER_WIDTH_MS,
        "post_window_active_excitatory_neurons": int(active.sum()),
        "active_neuron_median_Hz": float(np.median(rate[:NE][active])) if active.any() else None,
        "mean_inhibitory_Hz": float(rate[NE:].mean()),
        "active_inhibitory_fraction": float((rate[NE:] > 0).mean()),
        "peak_100ms_late_population_Hz": float(bins[2000:].max()),
        "first_above_10Hz_s_after_training_start": first_high_bin / 10 if first_high_bin is not None else None,
        "stimulus_active_at_first_above_10Hz": cue,
        "most_active_stimulus_group": max(group_shares, key=lambda group: group["spike_share"]),
    }
    (run / "figure_1c_group_diagnostic.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weight_differences(left, right, ne=NE):
    """Compare the on-disk post-by-pre weights in bounded row blocks."""
    limits = {"E": (0, ne), "I": (ne, left.shape[0])}
    result = {}
    for pre, (x0, x1) in limits.items():
        for post, (y0, y1) in limits.items():
            edges = changed_adjacencies = changed_edges = 0
            total_error = max_error = 0.0
            for first in range(y0, y1, 250):
                slc = np.s_[first:min(first + 250, y1), x0:x1]
                a, b = left[slc], right[slc]
                present_a, present_b = a != 0, b != 0
                edges += np.count_nonzero(present_a | present_b)
                changed_adjacencies += np.count_nonzero(present_a != present_b)
                changed_edges += np.count_nonzero(a != b)
                error = np.abs(a - b)
                total_error += float(error.sum())
                max_error = max(max_error, float(error.max()))
            result[f"{pre}_to_{post}"] = {
                "nonzero_in_either": int(edges),
                "different_adjacencies": int(changed_adjacencies),
                "different_weights": int(changed_edges),
                "mean_absolute_weight_difference_pF": total_error / edges if edges else 0.0,
                "maximum_absolute_weight_difference_pF": max_error,
            }
    return result


def compare_training(left, right):
    left_bins = np.fromfile(left / "training_bins.bin", dtype="<i8")
    right_bins = np.fromfile(right / "training_bins.bin", dtype="<i8")
    changed_bins = np.flatnonzero(left_bins != right_bins)
    abs_rate_change = np.abs(left_bins - right_bins) / (NE * 0.1)
    matrices = [np.memmap(run / "trained_weights.bin", dtype="<f8", mode="r", shape=(N, N))
                for run in (left, right)]
    return {
        "first_different_100ms_bin_start_sim_s": float(changed_bins[0] / 10) if len(changed_bins) else None,
        "mean_absolute_100ms_E_rate_difference_Hz": float(abs_rate_change.mean()),
        "maximum_absolute_100ms_E_rate_difference_Hz": float(abs_rate_change.max()),
        "final_weights": weight_differences(*matrices),
    }


def compare_fig2(left, right):
    files = ["members.bin", "figure_2cde.png"] + [
        f"{stage}_{kind}.bin"
        for stage in ("before", "after") for kind in ("spikes", "counts", "bins")
    ]
    trained_file = "trained_weights.bin"
    trained = [(run / trained_file).exists() for run in (left, right)]
    if trained[0] != trained[1]:
        raise ValueError("Compare two independently trained runs or two snapshot probes")
    stages = ("before", "after", "training") if trained[0] else ("before", "after")
    if trained[0]:
        files.extend([trained_file, "training_counts.bin", "training_bins.bin"])

    metrics = []
    for run in (left, right):
        require_complete(run)
        vals = json.loads((run / "figure_2cde_metrics.json").read_text())
        if (vals["neurons"], vals["excitatory"]) != (N, NE):
            raise ValueError(f"Not the full network: {run}")
        for stage in stages:
            if (run / f"{stage}_counts.bin").stat().st_size != N * 8:
                raise ValueError(f"Missing neuron counts at {stage}: {run}")
            bins = 16100 if stage == "training" else 140
            if (run / f"{stage}_bins.bin").stat().st_size != bins * 8:
                raise ValueError(f"Unexpected simulated duration at {stage}: {run}")
        if trained[0] and (run / trained_file).stat().st_size != N * N * 8:
            raise ValueError(f"Missing full trained weight matrix: {run}")
        vals.pop("simulation_backend", None)
        vals.pop("weight_source", None)
        metrics.append(vals)

    report = {
        "left": str(left),
        "right": str(right),
        "byte_identical": {name: checksum(left / name) == checksum(right / name) for name in files},
        "metrics_identical": metrics[0] == metrics[1],
        "metrics": metrics,
    }
    if trained[0]:
        report["training"] = compare_training(left, right)
    return report


def compare_fig6(before_run, full_run):
    for run in (before_run, full_run):
        require_complete(run)
    members_match = all(
        checksum(before_run / f"{name}_members.bin") == checksum(full_run / f"{name}_members.bin")
        for name in ("old", "new")
    )
    before_spikes = []
    for run in (before_run, full_run):
        times, cells = read_spikes(run, "remap")
        select = (6500 <= times) & (times < 10000)
        before_spikes.append(np.column_stack((times[select], cells[select])))
    spikes_match = np.array_equal(*before_spikes)

    short_before = json.loads((before_run / "figure_6b_metrics.json").read_text())
    before = json.loads((full_run / "figure_6b_metrics.json").read_text())
    after = json.loads((full_run / "figure_6c_metrics.json").read_text())
    if before["window_ms"] != [6500, 10000] or after["window_ms"] != [6410000, 6413500]:
        raise ValueError("Expected the full Fig. 6 observation windows")
    author_weights, author_members = read_author_snapshot()
    author_members_match = np.array_equal(
        author_members, np.fromfile(full_run / "old_members.bin", dtype="<i8").reshape(300, 20)
    )
    weight_file = full_run / "retrained_weights.bin"
    if weight_file.stat().st_size != N * N * 8:
        raise ValueError("Expected the full retrained weight matrix")
    retrained_weights = np.memmap(weight_file, mode="r", dtype="<f8", shape=(N, N))
    changes = weight_differences(author_weights, retrained_weights)

    def observation(metrics, members):
        group = metrics[members]
        durations = [end - start for bouts in group["assembly_bouts_at_or_above_20_hz_ms"]
                     for start, end in bouts]
        return {
            "assemblies_at_or_above_20_hz": group["assemblies_at_or_above_20_hz"],
            "strongest_assembly_peak_hz": group["strongest_assembly_peak_hz"],
            "bouts_at_or_above_20_hz": len(durations),
            "median_bout_ms": float(np.median(durations)) if durations else None,
            "longest_bout_ms": max(durations, default=0),
            "mean_existing_within_assembly_ee_pF": group["mean_existing_within_assembly_ee_pF"],
        }

    observations = {period: {name: observation(metrics, name) for name in ("old", "new")}
                    for period, metrics in (("before", before), ("after", after))}
    group_count = "assemblies_at_or_above_20_hz"
    group_weight = "mean_existing_within_assembly_ee_pF"
    activity_switch = (observations["before"]["old"][group_count] > observations["before"]["new"][group_count]
                       and observations["after"]["new"][group_count] > observations["after"]["old"][group_count])
    old_weights_fell = observations["after"]["old"][group_weight] < observations["before"]["old"][group_weight]
    new_weights_rose = observations["after"]["new"][group_weight] > observations["before"]["new"][group_weight]
    report = {
        "before_membership_match": members_match,
        "before_spike_events_match": spikes_match,
        "before_metrics_match": short_before == before,
        "old_membership_matches_author": author_members_match,
        "topology_preserved": all(value["different_adjacencies"] == 0 for value in changes.values()),
        "fixed_weights_preserved": all(changes[key]["different_weights"] == 0 for key in ("E_to_I", "I_to_I")),
        "activity_switch_at_20_hz": activity_switch,
        "old_within_assembly_mean_weight_fell": old_weights_fell,
        "new_within_assembly_mean_weight_rose": new_weights_rose,
        "observations": observations,
        "weight_changes_by_synapse_type": changes,
    }
    (full_run / "figure_6bc_diagnostic.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fig1", "fig2", "fig6"))
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path, help="Fig. 1 membership file, second Fig. 2 run or full Fig. 6 run")
    args = parser.parse_args()
    report = {"fig1": fig1_groups, "fig2": compare_fig2, "fig6": compare_fig6}[args.mode](args.run, args.reference)
    print(json.dumps(report, indent=2))
