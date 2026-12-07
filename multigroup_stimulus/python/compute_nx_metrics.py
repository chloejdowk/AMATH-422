"""Build the excitatory 0/1 networks and compute the four networkx metrics. Run after training.

Network definition: E->E only (neuron Ne excluded when the code quirk is on), strongest round(density*N*(N-1))
weights, ties broken at random with seed 1. Edge i->j means a synapse from neuron i to neuron j.
Exact betweenness is the slow step (all three 4000-neuron networks took about 4 minutes on 4 processes of an
8-core Apple laptop). For a quick look use --betweenness-samples 200, which estimates betweenness from 200 source neurons; do not report those numbers.

Betweenness is split over --workers processes (each source neuron's contribution is independent); the result equals
nx.betweenness_centrality. Lower --workers if memory runs short.

  python3 compute_nx_metrics.py [--experiment NAME] [--density 0.02] [--betweenness-samples K] [--workers N]
Writes results/NAME/derived/{initial,multi_trained}_*, and results/authors/authors_* if LKD_TRAINED_H5 is set."""
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from mg_io import AUTHORS, Experiment, command_line, load_authors_weights, load_final, load_initial, trained_h5


def strongest_graph(W, n, density=0.02, seed=1):
    """Boolean adjacency [pre, post] of the strongest E->E weights among the first n neurons."""
    w = W[:n, :n].ravel(order="F").copy()                             # column-major, to match MATLAB find()
    w[::n + 1] = 0
    idx = np.flatnonzero(w > 0)
    tie = np.random.RandomState(seed).random_sample(len(idx))         # same sequence as MATLAB mt19937ar
    keep = idx[np.lexsort((tie, -w[idx]))][:int(np.floor(density * n * (n - 1) + 0.5))]
    A = np.zeros(n * n, bool)
    A[keep] = True
    return A.reshape((n, n), order="F")


_G = None


def _init_worker(nodes, edges):
    global _G
    _G = nx.DiGraph()
    _G.add_nodes_from(nodes)
    _G.add_edges_from(edges)


def _partial_betweenness(sources):
    return nx.betweenness_centrality_subset(_G, sources=sources, targets=list(_G), normalized=False)


def betweenness(G, workers=1):
    """Exact normalized betweenness of a directed graph, as nx.betweenness_centrality, using several processes."""
    n = G.number_of_nodes()
    if workers <= 1 or n < 3:
        bc = nx.betweenness_centrality(G, normalized=True)
        return np.array([bc[v] for v in G])
    nodes = list(G)
    chunks = [nodes[i::8 * workers] for i in range(8 * workers)]
    total = np.zeros(n)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(nodes, list(G.edges()))) as pool:
        for part in pool.map(_partial_betweenness, [c for c in chunks if c]):
            total += np.array([part[v] for v in nodes])
    return total / ((n - 1) * (n - 2))


def metrics(G, k=None, log=lambda s: None, workers=1):
    n = G.number_of_nodes()
    scc = max(nx.strongly_connected_components(G), key=len)
    out = {"nodes": n, "edges": G.number_of_edges(), "largest_scc_nodes": len(scc)}
    out["average_clustering"] = nx.average_clustering(G)              # directed (Fagiolo 2007)
    log("clustering done")
    hist = Counter()                                                  # all ordered pairs of the whole graph
    for source in G:
        hist.update(nx.single_source_shortest_path_length(G, source).values())
    del hist[0]
    out["path_length_histogram"] = {str(i): v for i, v in sorted(hist.items())}
    out["unreachable_pairs"] = n * (n - 1) - sum(hist.values())
    log("path histogram done")
    # defined only for a strongly connected graph, so use the largest strongly connected component
    out["average_shortest_path_length"] = nx.average_shortest_path_length(G.subgraph(scc).copy())
    log("average shortest path length done")
    if k is None:
        values = betweenness(G, workers)
    else:                                                             # estimate from k source neurons
        bc = nx.betweenness_centrality(G, k=min(k, n), normalized=True, seed=0)
        values = np.array([bc[v] for v in G])
    out.update(betweenness_samples=k, betweenness_mean=float(values.mean()), betweenness_sd=float(values.std(ddof=1)),
               betweenness_median=float(np.median(values)), betweenness_max=float(values.max()))
    log("betweenness done")
    return out, values


def run_one(name, W, n, folder, density, k, workers):
    G = nx.from_numpy_array(strongest_graph(W, n, density), create_using=nx.DiGraph)
    out, values = metrics(G, k, log=lambda s: print(name, s, flush=True), workers=workers)
    out["density"] = density
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_metrics.json").write_text(json.dumps(out, indent=1))
    np.savetxt(folder / f"{name}_betweenness.csv", values, fmt="%.17g")


def main():
    parser = command_line(__doc__)
    parser.add_argument("--density", type=float, default=0.02)
    parser.add_argument("--betweenness-samples", type=int)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = parser.parse_args()
    exp = Experiment(a.experiment)
    W0, P = load_initial(exp, "multi")
    run_one("initial", W0, P["last_e"], exp.derived, a.density, a.betweenness_samples, a.workers)
    d = load_final(exp, "multi")
    run_one("multi_trained", d["W"], d["P"]["last_e"], exp.derived, a.density, a.betweenness_samples, a.workers)
    old = AUTHORS / "authors_metrics.json"
    wanted = (a.density, a.betweenness_samples)
    done = old.exists() and (lambda j: (j.get("density"), j.get("betweenness_samples")))(json.loads(old.read_text())) == wanted
    if trained_h5() and not done:
        run_one("authors", load_authors_weights()[0], 3999, AUTHORS, a.density, a.betweenness_samples, a.workers)


if __name__ == "__main__":
    main()
