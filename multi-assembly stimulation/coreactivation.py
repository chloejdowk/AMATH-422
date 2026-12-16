"""Correlation of spontaneous firing rates between assembly pairs after training (Figure 17D and E).
Rates of each pair's non-shared neurons, 100 ms bins, over the recorded spontaneous spikes."""
import numpy as np

from load_runs import DERIVED, assemblies, costimulated, load_final


def main():
    DERIVED.mkdir(parents=True, exist_ok=True)
    multi_co = costimulated(load_final("multi")["combos"])
    for run in ("single", "multi", "matched"):
        d = load_final(run)
        members = [set(m.tolist()) for m in assemblies(d)]
        neuron, t = d["raster1"][0].astype(int), d["raster1"][1]
        edges = np.arange(t.min() // 100 * 100, t.max() + 100, 100)
        own_co = costimulated(d["combos"]) if d["combos"] is not None else np.zeros((20, 20), bool)
        rows = []
        for i in range(20):
            for j in range(i + 1, 20):
                ri = np.histogram(t[np.isin(neuron, list(members[i] - members[j]))], edges)[0]
                rj = np.histogram(t[np.isin(neuron, list(members[j] - members[i]))], edges)[0]
                r = np.corrcoef(ri, rj)[0, 1] if ri.std() > 0 and rj.std() > 0 else np.nan
                rows.append((i + 1, j + 1, r, own_co[i, j], multi_co[i, j]))
        R = np.array(rows, float)
        np.savetxt(DERIVED / f"coreactivation_{run}.csv", R, delimiter=",", fmt="%.6g",
                   header="a,b,r,costim_this_run,costim_in_multi", comments="")
        co = R[:, 4 if run == "single" else 3] > 0
        print(f"{run}: mean r co-stimulated {np.nanmean(R[co, 2]):.2f}, other {np.nanmean(R[~co, 2]):.2f}; "
              f"co-stimulated pairs with r > 0.3: {100 * np.mean(R[co, 2] > 0.3):.0f}%")


if __name__ == "__main__":
    main()
