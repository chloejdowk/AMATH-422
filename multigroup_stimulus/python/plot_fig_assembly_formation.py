"""Panels b-e in the style of Fig. 2 of Litwin-Kumar & Doiron (2014), excitatory neurons only."""
import matplotlib.pyplot as plt
import numpy as np

from mg_io import AUTHORS, Experiment, command_line, load_authors, load_final, load_initial, parula, trained_h5


def assembly_rates(raster, members, start, stop, binms=100):
    """Mean member firing rate (Hz) per assembly and time bin, spikes in (start, stop]."""
    keep = (raster[1] > start) & (raster[1] <= stop)
    ids, times = raster[0, keep], raster[1, keep]
    edges = np.arange(start, stop + binms / 2, binms)
    return np.array([np.histogram(times[np.isin(ids, m)], edges)[0] / (len(m) * binms / 1000) for m in members])


def win_wout(W, members, NE):
    """Mean existing E->E weight within each assembly, and from its members to E non-members."""
    NP = len(members)
    out = np.zeros((2, NP))
    for p, m in enumerate(members):
        for k, targets in enumerate((m - 1, np.setdiff1d(np.arange(NE), m - 1))):
            block = W[np.ix_(m - 1, targets)]
            out[k, p] = block[block != 0].mean()
    return out


def plot(exp, run):
    authors = run == "authors"
    d = load_authors() if authors else load_final(exp, run)
    W0 = d["W0"] if authors else load_initial(exp, run)[0]
    NE, NP, JEEMAX = d["P"]["Ne"], d["P"]["Npop"], d["P"]["jeemax"]
    members = [np.sort(row[row > 0]) for row in d["pop"]]             # 1-based neuron numbers, as in the raster
    sample = np.loadtxt((AUTHORS if authors else exp.derived) / "graph_sample.csv", delimiter=",", dtype=int)
    sel, grp = sample[:, 0] - 1, sample[:, 1] - 1
    assert all(np.isin(sel[grp == p] + 1, members[p]).all() for p in range(3)), "sample does not match these assemblies"
    fig, ax = plt.subplots(3, 3, figsize=(16, 11), layout="constrained")

    final = win_wout(d["W"], members, NE) if authors else None
    for k, (a, label) in enumerate(((ax[0, 0], r"$\langle W_{in}\rangle$ (pF)"), (ax[1, 0], r"$\langle W_{out}\rangle$ (pF)"))):
        if authors:                                                   # no training history exists: final value per assembly
            a.plot(np.arange(1, NP + 1), final[k], "o", mfc="0.7", mec="k")
            a.set(xlim=(0, NP + 1), xlabel="Assembly", ylabel=label)
        else:
            t = np.arange(d["Wrec"].shape[2])
            a.plot(t, d["Wrec"][k, :NP].T, color="0.7", lw=0.6)
            a.plot(t, d["Wrec"][k, :NP].mean(0), "k", lw=1.6)
            a.set(xlabel="Time (s)", ylabel=label)
        a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].axhline(JEEMAX, color="k", ls=":", lw=0.8)
    if authors:
        ax[0, 0].set_ylim(2, JEEMAX + 0.6)
        ax[0, 0].set_title("b: final weights (training history not in file)")
        fig.suptitle("Litwin-Kumar and Doiron trained network (trained.h5); spontaneous activity simulated here")
    else:
        ax[0, 0].set_title("b: within-assembly weight")
    ax[2, 0].axis("off")

    angle = 2 * np.pi * np.arange(len(sel)) / len(sel)
    xy = np.c_[np.cos(angle), np.sin(angle)]
    colors = np.array([(0, 0.447, 0.741), (0.85, 0.325, 0.098), (0.929, 0.694, 0.125)])[grp]
    for a, W, title in ((ax[0, 1], W0, "c: before training"), (ax[1, 1], d["W"], "c: after training")):
        for i, j in zip(*np.nonzero(W[np.ix_(sel, sel)] > 0.5 * JEEMAX)):
            a.plot(xy[[i, j], 0], xy[[i, j], 1], color=(1, 0.55, 0), alpha=0.5, lw=0.7)
        a.scatter(xy[:, 0], xy[:, 1], s=26, c=colors, zorder=3)
        a.set_aspect("equal"); a.axis("off"); a.set_title(title)

    for a, raster, start, title in ((ax[0, 2], d["raster0"], 2000.0, "d: spontaneous, before"),
                                    (ax[1, 2], d["raster1"], d["t0"] + 12000, "d: spontaneous, after")):
        keep = (raster[1] > start) & (raster[1] <= start + 3000)
        ids, times = raster[0, keep].astype(int), (raster[1, keep] - start) / 1000
        row = 0
        for m in members:                                             # a neuron in several assemblies appears in each
            hit = np.isin(ids, m)
            a.plot(times[hit], row + 1 + np.searchsorted(m, ids[hit]), "k.", ms=0.8)
            row += len(m)
        a.set(xlim=(0, 3), ylim=(0, row), xlabel="Time (s)", ylabel="Neuron (grouped by assembly)", title=title)
        a.spines[["top", "right"]].set_visible(False)

    for a, raster, start, stop, title in ((ax[2, 1], d["raster0"], 1000.0, 9000.0, "e: assembly rate (Hz), before"),
                                          (ax[2, 2], d["raster1"], d["t0"] + 10000, d["t0"] + 40000, "e: assembly rate (Hz), after")):
        R = assembly_rates(raster, members, start, stop)
        duration = R.shape[1] * 0.1
        im = a.imshow(R, aspect="auto", cmap=parula(exp), vmin=0, vmax=15, interpolation="none", extent=(0, duration, NP + 0.5, 0.5))
        a.set_xlim(0, min(10, duration)); a.set_yticks(range(2, NP + 1, 2))
        a.set(xlabel="Time (s)", ylabel="Assembly", title=title)
        fig.colorbar(im, ax=a)
    exp.save(fig, f"fig_assembly_formation_{run}.png")


def main(experiment="default"):
    exp = Experiment(experiment)
    plot(exp, "multi")
    if trained_h5() and (AUTHORS / "spontaneous.mat").exists():
        plot(exp, "authors")
    else:
        print("skipped the authors' figure: set LKD_TRAINED_H5 and run simulate_authors.m first (optional)")


if __name__ == "__main__":
    main(command_line(__doc__).parse_args().experiment)
