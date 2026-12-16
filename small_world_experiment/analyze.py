"""Unweighted directed paths in graphs of the strongest excitatory synapses."""

import csv
from pathlib import Path

import h5py
import networkx as nx
import numpy as np


DENSITY = 0.02


def distances(graph):
    """Zero denotes a self-pair or an unreachable target. Nodes are numbered 0..n-1."""
    n = len(graph)
    hops = np.zeros((n, n), dtype=np.uint16)
    for source, lengths in nx.all_pairs_shortest_path_length(graph):
        hops[source, list(lengths)] = list(lengths.values())
    return hops


def summarize(name, graph, hops):
    n = len(graph)
    total = n * (n - 1)
    reachable = np.count_nonzero(hops)
    return {
        "condition": name,
        "clustering": f"{nx.average_clustering(graph):.6f}",
        "mean_reachable_hops": f"{hops.sum() / reachable:.6f}" if reachable else "",
        "reachable_pairs": reachable,
        "unreachable_pairs": total - reachable,
        "unreachable_percent": f"{100 * (total - reachable) / total:.6f}",
    }


def compare_pairs(original, recruit):
    """Separate changes in path length from changes in which pairs can be reached."""
    for name, mask in [
        ("common", (original > 0) & (recruit > 0)),
        ("new", (original == 0) & (recruit > 0)),
        ("lost", (original > 0) & (recruit == 0)),
    ]:
        print(f"{name}: {np.count_nonzero(mask):,} ordered pairs", end="")
        for label, hops in [("original", original), ("recruit40", recruit)]:
            values = hops[mask]
            if values.any():
                print(f", {label} mean {values.mean():.6f} hops", end="")
        print()


def analyze(snapshot, paths, output, n, ne, seed):
    # Both on-disk formats store postsynaptic rows. Use source -> target below.
    with h5py.File(snapshot, "r") as archive:
        wiring = archive["data/weights"][:ne, :ne].T > 0
    edges = np.nonzero(wiring)
    count = round(DENSITY * ne * (ne - 1))
    # All untrained weights tie. Reuse the same random priorities for trained ties.
    tie = np.random.default_rng([seed, 4]).random(len(edges[0]))
    rows = []
    for name in ("untrained", "original", "timing", "recruit40"):
        if name == "untrained":
            selected = np.argsort(tie)[:count]
        else:
            weights = np.memmap(paths[name], mode="r", dtype="<f8", shape=(n, n)).T[:ne, :ne]
            if not np.isfinite(weights).all() or not np.array_equal(weights != 0, wiring):
                raise ValueError(f"Invalid weights or changed wiring in {name}")
            strengths = weights[edges]
            if np.any(strengths <= 0):
                raise ValueError(f"Expected positive synaptic strengths in {name}")
            selected = np.lexsort((tie, -strengths))[:count]
        graph = nx.DiGraph()
        graph.add_nodes_from(range(ne))
        graph.add_edges_from(zip(edges[0][selected].tolist(), edges[1][selected].tolist()))
        if graph.number_of_edges() != count:
            raise ValueError("Unexpected edge count")
        hops = distances(graph)
        rows.append(summarize(name, graph, hops))
        print(rows[-1], flush=True)
        if name == "original":
            original = hops
        elif name == "recruit40":
            compare_pairs(original, hops)

    with Path(output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows
