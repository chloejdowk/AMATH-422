"""Clustering, path length and small-world index of the strongest-weight E->E graphs (Figure 18).

Graph: the strongest E->E weights at a density of 2% of all ordered pairs of excitatory neurons.
Reference: 10 rewirings that keep every neuron's in-degree and out-degree.
sigma = (C / C_null) * (E / E_null), C = directed clustering, E = global efficiency over all ordered pairs.
Takes several minutes."""
import json

import numba
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from load_runs import DERIVED, load_final, load_initial

DENSITY, N_NULL = 0.02, 10


def strongest_graph(W, n, density=DENSITY, seed=1):
    """Boolean adjacency [pre, post] of the strongest E->E weights; ties are broken at random."""
    w = W[:n, :n].ravel(order="F").copy()
    w[::n + 1] = 0                                                     # no self-connections
    idx = np.flatnonzero(w > 0)
    tie = np.random.RandomState(seed).random_sample(len(idx))
    keep = idx[np.lexsort((tie, -w[idx]))][:int(np.floor(density * n * (n - 1) + 0.5))]
    A = np.zeros(n * n, bool)
    A[keep] = True
    return A.reshape((n, n), order="F")


def clustering(A):
    """Directed clustering (Fagiolo 2007) averaged over neurons; same as networkx.average_clustering."""
    A = sp.csr_matrix(A, dtype=float)
    S = A + A.T
    num = np.asarray((S @ S).multiply(S).sum(axis=1)).ravel()
    dtot = np.asarray(A.sum(0)).ravel() + np.asarray(A.sum(1)).ravel()
    dbi = np.asarray(A.multiply(A.T).sum(1)).ravel()
    den = 2 * (dtot * (dtot - 1) - 2 * dbi)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0).mean()


def paths(A):
    """Global efficiency (unreachable pairs count as 0), unreachable fraction, mean hops over reachable pairs."""
    D = shortest_path(sp.csr_matrix(A, dtype=float), unweighted=True, directed=True)
    d = D[~np.eye(len(D), dtype=bool)]
    reach = np.isfinite(d)
    return {"efficiency": float(np.mean(np.where(reach, 1 / np.where(reach, d, 1), 0))),
            "unreachable": float(1 - reach.mean()),
            "mean_hops_reachable": float(d[reach].mean())}


@numba.njit
def _swap(A, src, dst, nswap, seed):
    """Degree-preserving rewiring (Maslov & Sneppen 2002): a->b, c->d become a->d, c->b."""
    np.random.seed(seed)
    E = len(src)
    done = 0
    tries = 0
    while done < nswap and tries < 20 * nswap:
        tries += 1
        i = np.random.randint(E)
        j = np.random.randint(E)
        a, b, c, d = src[i], dst[i], src[j], dst[j]
        if a == d or c == b or a == c or b == d or A[a, d] or A[c, b]:
            continue
        A[a, b] = False
        A[c, d] = False
        A[a, d] = True
        A[c, b] = True
        dst[i] = d
        dst[j] = b
        done += 1
    return A


def rewire(A, rng, swaps_per_edge=10):
    src, dst = np.nonzero(A)
    return _swap(A.copy(), src.astype(np.int64), dst.astype(np.int64), swaps_per_edge * len(src),
                 int(rng.integers(1 << 30)))


def main():
    DERIVED.mkdir(parents=True, exist_ok=True)
    W0, P = load_initial("multi")
    nets = {"untrained": W0}
    for run in ("single", "multi", "matched"):
        nets[run] = load_final(run)["W"]
    rng = np.random.default_rng(1)                  # one generator for all networks: keep the order above
    summary = {}
    for name, W in nets.items():
        A = strongest_graph(W, P["last_e"])
        out = {"clustering": float(clustering(A)), **paths(A)}
        null = []
        for _ in range(N_NULL):
            B = rewire(A, rng)
            null.append((clustering(B), paths(B)["efficiency"]))
        null_c, null_e = np.array(null).mean(0)
        out["clustering_ratio"] = out["clustering"] / float(null_c)
        out["efficiency_ratio"] = out["efficiency"] / float(null_e)
        out["small_world_index"] = out["clustering_ratio"] * out["efficiency_ratio"]
        summary[name] = out
        print(name, {k: round(v, 3) for k, v in out.items()}, flush=True)
    (DERIVED / "network_metrics.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
