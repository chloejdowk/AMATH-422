"""Figures 16, 17 and 18 of the report. Run pair_weights.py, coreactivation.py and network_metrics.py first."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from load_runs import DERIVED, FIGURES, assemblies, costimulated, load_final

FIGURES.mkdir(exist_ok=True)
S = json.loads((DERIVED / "network_metrics.json").read_text())
NETS = ["untrained", "single", "multi", "matched"]
COL = dict(untrained="#8C8C8C", single="#0072B2", multi="#E69F00", matched="#009E73")
NAME = dict(untrained="Untrained", single="Single", multi="Multi", matched="Matched")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.5, "savefig.dpi": 300})
def letter(ax, s, title): ax.set_title(rf"$\bf{{{s}}}$  {title}", loc="left")

multi = load_final("multi")
members = [np.sort(r[r > 0]) for r in multi["pop"]]   # every neuron a stimulus drives
combos = multi["combos"]
sizes = [len(set(np.concatenate([members[a - 1] for a in c[c > 0]]))) for c in combos]
print("neurons driven per stimulus: single %.0f, multi %.0f" % (np.mean([len(m) for m in members]), np.mean(sizes)))

# ---- design and activity
fig, ax = plt.subplots(2, 2, figsize=(6.5, 5), layout="constrained")
M = np.zeros((20, 20))
for j, c in enumerate(combos): M[c[c > 0] - 1, j] = 1
ax[0, 0].imshow(M, cmap=ListedColormap(["white", COL["multi"]]), aspect="auto", extent=(.5, 20.5, 20.5, .5))
ax[0, 0].set(xticks=[1, 5, 10, 15, 20], yticks=[1, 5, 10, 15, 20], xlabel="Stimulus (presentation order)", ylabel="Assembly")
letter(ax[0, 0], "A", "Multi-group stimuli")
for a, key, start, s, t in ((ax[1, 0], "raster0", 2000., "C", "Spontaneous, before"),
                            (ax[1, 1], "raster1", (multi["t0"] + 12000), "D", "Spontaneous, after")):
    r = multi[key]; k = (r[1] > start) & (r[1] <= start + 3000)
    ids, tm = r[0, k].astype(int), (r[1, k] - start) / 1000
    row = 0
    for m in members:
        h = np.isin(ids, m)
        a.plot(tm[h], row + 1 + np.searchsorted(m, ids[h]), "k.", ms=1.2, mew=0, rasterized=True); row += len(m)
    a.set(xlim=(0, 3), ylim=(0, row), xlabel="Time (s)", ylabel="Neuron (by assembly)"); letter(a, s, t)
start = multi["t0"] + 10000
r = multi["raster1"]; k = (r[1] > start) & (r[1] <= start + 10000)
edges = np.arange(start, start + 10001, 100)
R = np.array([np.histogram(r[1, k][np.isin(r[0, k], m)], edges)[0] / (len(m) * .1) for m in members])
im = ax[0, 1].imshow(R, aspect="auto", cmap="viridis", vmin=0, vmax=15, extent=(0, 10, 20.5, .5), interpolation="none")
ax[0, 1].set(yticks=[1, 5, 10, 15, 20], xlabel="Time (s)", ylabel="Assembly"); letter(ax[0, 1], "B", "Assembly rates, after")
fig.colorbar(im, ax=ax[0, 1], label="Hz")
fig.savefig(FIGURES / "fig_multi_activity.pdf"); fig.savefig(FIGURES / "fig_multi_activity.png"); plt.close(fig)

# ---- links between assemblies
fig = plt.figure(figsize=(6.5, 4.6), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.05])
ax = top.subplots(1, 3, sharey=True)
for a, run, s, t in zip(ax, ["single", "multi", "matched"], "ABC", ["Single", "Multi", "Matched"]):
    W = np.loadtxt(DERIVED / f"pairweights_{run}.csv", delimiter=",")
    im = a.imshow(np.nan_to_num(W, nan=2), vmin=2, vmax=6, cmap="viridis")
    own = load_final("matched" if run == "matched" else "multi")["combos"]
    y, x = np.nonzero(costimulated(own)); a.plot(x, y, "s", mfc="none", mec="white", ms=3, mew=.5)
    a.set(xticks=[0, 9, 19], xticklabels=[1, 10, 20], yticks=[0, 9, 19], yticklabels=[1, 10, 20], xlabel="Postsynaptic")
    letter(a, s, t)
ax[0].set_ylabel("Presynaptic assembly")
top.colorbar(im, ax=ax, label="Mean E→E weight (pF)", shrink=.85)
ax = bot.subplots(1, 2)
rng = np.random.default_rng(0)
for k, run in enumerate(["single", "multi", "matched"]):
    R = np.loadtxt(DERIVED / f"coreactivation_{run}.csv", delimiter=",", skiprows=1)
    W = np.loadtxt(DERIVED / f"pairweights_{run}.csv", delimiter=",")
    own = R[:, 4 if run == "single" else 3] > 0
    for j, sel in enumerate((own, ~own)):
        v = R[sel, 2]; x = 2.6 * k + j
        ax[0].scatter(x + rng.uniform(-.25, .25, len(v)), v, s=6, color=COL[run], alpha=.6 if j == 0 else .2, lw=0)
        ax[0].plot([x - .35, x + .35], [np.nanmean(v)] * 2, "k", lw=1.5)
    a_, b_ = R[:, 0].astype(int) - 1, R[:, 1].astype(int) - 1
    ax[1].scatter((W[a_, b_] + W[b_, a_]) / 2, R[:, 2], s=6, color=COL[run], alpha=.6, lw=0, label=NAME[run])
ax[0].set_xticks([0, 1, 2.6, 3.6, 5.2, 6.2], ["co*", "other", "co", "other", "co", "other"], fontsize=7)
for k, run in enumerate(["single", "multi", "matched"]):
    ax[0].text(2.6 * k + .5, 1.12, NAME[run], color=COL[run], ha="center", fontweight="bold")
ax[0].set(ylim=(-.5, 1.25), ylabel="Rate correlation"); letter(ax[0], "D", "Co-reactivation")
ax[1].set(xlabel="Mean weight between pair (pF)", ylabel="Rate correlation"); letter(ax[1], "E", "Correlation vs. weight")
ax[1].legend(frameon=False, loc="lower right", fontsize=7)
fig.savefig(FIGURES / "fig_multi_links.pdf"); fig.savefig(FIGURES / "fig_multi_links.png"); plt.close(fig)

# ---- network metrics (titles as in the report's Figure 15)
fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.5), layout="constrained")
x = np.arange(4)
for a, key, t, fmt in ((ax[0], "clustering", "Clustering coefficient", "{:.3f}"),
                       (ax[1], "mean_hops_reachable", "Average shortest path length", "{:.2f}"),
                       (ax[2], "small_world_index", r"Small-world index $\sigma$", "{:.2f}")):
    v = [S[n][key] for n in NETS]
    a.bar(x, v, .65, color=[COL[n] for n in NETS])
    for i, val in enumerate(v): a.text(i, val, fmt.format(val), ha="center", va="bottom", fontsize=7)
    a.set_xticks(x, [NAME[n] for n in NETS], rotation=45); a.set_ylim(0, max(v) * 1.15)
    a.set_title(t + "\n(top 2% of E->E)", fontsize=8)
fig.savefig(FIGURES / "fig_multi_network.pdf"); fig.savefig(FIGURES / "fig_multi_network.png"); plt.close(fig)
