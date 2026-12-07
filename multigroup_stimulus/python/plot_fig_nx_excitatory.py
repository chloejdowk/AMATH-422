"""The four networkx metrics, excitatory-only graphs. Run compute_nx_metrics.py first."""
import json

import matplotlib.pyplot as plt
import numpy as np

from mg_io import AUTHORS, Experiment, command_line

NETS = (("authors", "Litwin-Kumar and Doiron", "#222222"),
        ("initial", "untrained", "#8c8c8c"),
        ("multi_trained", "multigroup", "#E69F00"))


def main(experiment="default"):
    exp = Experiment(experiment)
    folder = lambda k: AUTHORS if k == "authors" else exp.derived
    nets = [net for net in NETS if (folder(net[0]) / f"{net[0]}_metrics.json").exists()]   # authors' network is optional
    D = {k: json.loads((folder(k) / f"{k}_metrics.json").read_text()) for k, _, _ in nets}
    B = {k: np.loadtxt(folder(k) / f"{k}_betweenness.csv") for k, _, _ in nets}
    n = len(nets)
    Lmax = max(int(L) for d in D.values() for L in d["path_length_histogram"])
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for a, key, fmt in ((ax[0, 0], "average_clustering", "{:.3f}"), (ax[0, 1], "average_shortest_path_length", "{:.2f}")):
        for i, (k, _, color) in enumerate(nets):
            a.bar(i, D[k][key], 0.6, color=color)
            a.text(i, D[k][key], fmt.format(D[k][key]), ha="center", va="bottom")
        a.set_xticks(range(n), [label.replace(" and ", "\nand ") for _, label, _ in nets])
        a.set_title(f"nx.{key}"); a.margins(y=0.12)
    width = 0.8 / n
    for i, (k, label, color) in enumerate(nets):
        d = D[k]
        total = d["nodes"] * (d["nodes"] - 1)
        hist = d["path_length_histogram"]
        y = [100 * hist.get(str(L), 0) / total for L in range(1, Lmax + 1)] + [100 * d["unreachable_pairs"] / total]
        ax[1, 0].bar(np.arange(Lmax + 1) + (i - (n - 1) / 2) * width, y, 0.95 * width, color=color, label=label)
        b = np.sort(B[k])
        ax[1, 1].plot(b, 1 - np.arange(len(b)) / len(b), color=color, lw=2, label=label, ls="--" if k == "authors" else "-")
    ax[1, 0].set_xticks(range(Lmax + 1), [str(L) for L in range(1, Lmax + 1)] + ["unreachable"])
    ax[1, 0].set(title="Shortest path length distribution", xlabel="Path length", ylabel="Ordered neuron pairs (%)")
    ax[1, 1].set(xscale="log", yscale="log", xlim=(1e-5, max(4e-2, 1.5 * max(b.max() for b in B.values()))), title="nx.betweenness_centrality",
                 xlabel="Betweenness (normalized)", ylabel="Fraction of neurons at or above")
    ax[1, 0].legend(frameon=False); ax[1, 1].legend(frameon=False)
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
    last = D[nets[-1][0]]
    fig.suptitle(f"Excitatory only ({last['nodes']:,} neurons): strongest {100 * last['density']:g}% of connections, one seed", fontsize=12)
    fig.tight_layout()
    exp.save(fig, "fig_multigroup_nx_excitatory.png", dpi=160)


if __name__ == "__main__":
    main(command_line(__doc__).parse_args().experiment)
