"""Mean E->E weight from each assembly to each other assembly (Figure 17A-C and E)."""
import numpy as np

from load_runs import DERIVED, assemblies, costimulated, load_final


def pair_means(W, members):
    """Mean weight of existing synapses from assembly a to b, shared neurons removed. Diagonal is NaN."""
    n = len(members)
    out = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(n):
            if a != b:
                pre = np.setdiff1d(members[a], members[b]) - 1
                post = np.setdiff1d(members[b], members[a]) - 1
                block = W[np.ix_(pre, post)]
                out[a, b] = block[block != 0].mean()
    return out


def main():
    DERIVED.mkdir(parents=True, exist_ok=True)
    multi_combos = load_final("multi")["combos"]
    off = ~np.eye(20, dtype=bool)
    for run in ("single", "multi", "matched"):
        d = load_final(run)
        M = pair_means(d["W"], assemblies(d))
        np.savetxt(DERIVED / f"pairweights_{run}.csv", M, delimiter=",", fmt="%.10g")
        # single training has no co-stimulation: compare the pairs that are co-stimulated in "multi"
        co = costimulated(d["combos"] if run != "single" else multi_combos)
        print(f"{run}: co-stimulated {M[co & off].mean():.2f} pF, other {M[~co & off].mean():.2f} pF; "
              f"above 5 pF: {(M[co & off] > 5).sum()} of {co.sum()} co-stimulated, {(M[~co & off] > 5).sum()} others")


if __name__ == "__main__":
    main()
