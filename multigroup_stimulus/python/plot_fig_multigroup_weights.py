"""Stimulus design, assembly-to-assembly weights, inhibitory input and weight growth."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from mg_io import Experiment, command_line, load_final, parula

cS, cM, cX = (0, 0.447, 0.698), (0.902, 0.624, 0), (0, 0.620, 0.451)


def pair_means(W, members):
    """Mean weight of existing synapses from assembly a to b, shared neurons removed. Diagonal undefined (NaN)."""
    NP = len(members)
    out = np.full((NP, NP), np.nan)
    for a in range(NP):
        for b in range(NP):
            if a != b:
                block = W[np.ix_(np.setdiff1d(members[a], members[b]), np.setdiff1d(members[b], members[a]))]
                out[a, b] = block[block != 0].mean()
    return out


def main(experiment="default", weight_clim=(2, 6)):
    exp = Experiment(experiment)
    multi, single = load_final(exp, "multi"), load_final(exp, "single")
    matched = load_final(exp, "matched") if exp.has("matched") else None
    P = multi["P"]
    NE, NP, JEI0, last = P["Ne"], P["Npop"], P["jei0"], P["last_e"]
    pop, combos = multi["pop"], multi["combos"]
    assert np.array_equal(pop, single["pop"]) and (matched is None or np.array_equal(pop, matched["pop"])), "runs must share assemblies"
    members = [row[(row > 0) & (row <= last)] - 1 for row in pop]     # 0-based
    M = np.zeros((NP, len(combos)))
    for i, row in enumerate(combos):
        M[row[row > 0] - 1, i] = 1
    CO = M @ M.T
    np.fill_diagonal(CO, 0)
    Wm, Wc = pair_means(multi["W"], members), pair_means(single["W"], members)
    off = ~np.eye(NP, dtype=bool)
    co = CO[off] > 0
    rows, cols = np.nonzero(CO)
    cmap = parula(exp)
    cmap.set_bad(cmap(0))                                             # as MATLAB imagesc draws the undefined diagonal
    ticks = np.arange(2, NP + 1, 2)

    fig, ax = plt.subplots(2, 3, figsize=(20, 11.5), layout="constrained")
    a = ax[0, 0]
    a.imshow(M, cmap=ListedColormap(["white", cM]), aspect="auto", interpolation="none", extent=(0.5, len(combos) + 0.5, NP + 0.5, 0.5))
    a.set_xticks(range(1, len(combos) + 1)); a.set_yticks(range(1, NP + 1))
    sizes = M.sum(0)
    a.set(xlabel="combination (stimulus), presented in this order", ylabel="assembly",
          title=f"a: multigroup stimuli ({int((sizes == 2).sum())} pairs, {int((sizes == 3).sum())} triples)")
    for a, W, title in ((ax[0, 1], Wm, "b: mean E→E weight between assemblies, multigroup\n(squares = co-stimulated)"),
                        (ax[0, 2], Wc, "c: same pairs, single-assembly control (never co-stimulated)")):
        im = a.imshow(W, cmap=cmap, vmin=weight_clim[0], vmax=weight_clim[1], interpolation="none", extent=(0.5, NP + 0.5, NP + 0.5, 0.5))
        a.plot(cols + 1, rows + 1, "ks", ms=6, mfc="none", mew=0.8)
        fig.colorbar(im, ax=a)
        a.set_xticks(ticks); a.set_yticks(ticks)
        a.set(xlabel="postsynaptic assembly", ylabel="presynaptic assembly", title=title)

    a = ax[1, 0]
    groups = [Wm[off][co], Wm[off][~co], Wc[off][co], Wc[off][~co]]
    for k, (v, x, color) in enumerate(zip(groups, (1, 2, 4, 5), (cM, cM, cS, cS))):
        jitter = (np.random.RandomState(k + 1).random_sample(len(v)) - 0.5) * 0.35   # same sequence as MATLAB
        a.scatter(x + jitter, v, s=14, color=color, alpha=0.35, linewidths=0)
        a.plot([x - 0.3, x + 0.3], [v.mean()] * 2, "k", lw=2)
    a.set_xticks((1, 2, 4, 5), ["co-stim.", "not", "co-stim.", "not"])
    a.text(0.27, 0.92, "multigroup", transform=a.transAxes, ha="center", color=tuple(0.8 * c for c in cM), weight="bold")
    a.text(0.77, 0.92, "single control", transform=a.transAxes, ha="center", color=cS, weight="bold")
    a.set(ylabel="mean E→E weight between assemblies (pF)", title=f"d: co-stimulated pairs (n={co.sum()}) vs others (n={(~co).sum()})")

    a = ax[1, 1]
    nmem = np.zeros(NE)
    for m in members:
        nmem[m] += 1
    nmem = np.minimum(nmem[:last], 3)
    runs = [(single, cS, "single"), (multi, cM, "multigroup")] + ([(matched, cX, "matched exposure")] if matched else [])
    for q, (run, color, label) in enumerate(runs):
        X = run["W"][NE:, :last]
        m = X.sum(0) / np.maximum((X > 0).sum(0), 1)                  # mean over existing I->E synapses
        means = []
        for k in range(4):
            v = np.sort(m[nmem == k])
            means.append(v.mean())
            lo, hi = (int(np.floor(p * len(v) + 0.5)) - 1 for p in (0.25, 0.75))     # same order statistics as MATLAB
            a.plot([k + (q - 1) * 0.2] * 2, [v[lo], v[hi]], color=color, lw=2)
        a.plot(np.arange(4) + (q - 1) * 0.2, means, "o", color=color, ms=7, label=label)
    a.axhline(JEI0, color="k", ls="--", lw=1, label="initial value")
    low, high = a.dataLim.y0, a.dataLim.y1                              # round the axis out to tens of pF
    a.set_ylim(10 * np.floor((low - 1) / 10), 10 * np.ceil(high / 10))
    a.set_xticks(range(4), [f"{name} (n={int((nmem == k).sum())})" for k, name in enumerate(("0", "1", "2", "3+"))])
    a.set(xlim=(-0.5, 3.5), xlabel="assemblies the E neuron belongs to", ylabel="mean incoming I→E weight (pF)",
          title="e: inhibitory input after training\n(dot = mean, bar = middle 50% of neurons)")
    a.legend(frameon=False, loc="upper left")

    a = ax[1, 2]
    exposure = M.sum(1).astype(int)
    ne = int(exposure.max()) + 1
    steps = ListedColormap(cmap(np.linspace(0, 1, ne)))
    for p in range(NP):
        a.plot(multi["Wrec"][0, p], color=steps(int(exposure[p])), lw=1.2, alpha=0.9)
    fig.colorbar(plt.cm.ScalarMappable(norm=BoundaryNorm(np.arange(ne + 1) - 0.5, ne), cmap=steps), ax=a, label="# combinations", ticks=range(ne))
    a.set(xlabel="Time (s)", ylabel=r"$\langle W_{in}\rangle$ per assembly (pF)",
          title="f: within-assembly weight, coloured by\n# combinations containing the assembly")
    for a in (ax[1, 0], ax[1, 1], ax[1, 2]):
        a.spines[["top", "right"]].set_visible(False)
    exp.save(fig, "fig_multigroup_weights.png")


if __name__ == "__main__":
    main(command_line(__doc__).parse_args().experiment)
