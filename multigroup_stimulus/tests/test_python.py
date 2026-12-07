"""python3 tests/test_python.py : graph construction and metrics on small cases with known answers."""
import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from compute_nx_metrics import betweenness, metrics, strongest_graph

W = np.zeros((4, 4))
W[0, 1], W[1, 2], W[2, 0], W[0, 2], W[3, 0], W[1, 1] = 9, 8, 7, 1, 0.5, 100
A = strongest_graph(W, 4, density=0.25)                       # 3 of 12 possible edges, self-connection ignored
assert sorted(zip(*map(list, np.nonzero(A)))) == [(0, 1), (1, 2), (2, 0)]
out, bc = metrics(nx.from_numpy_array(A[:3, :3], create_using=nx.DiGraph))      # directed 3-cycle
assert out["average_shortest_path_length"] == 1.5 and out["unreachable_pairs"] == 0
assert out["path_length_histogram"] == {"1": 3, "2": 3}
assert np.isclose(out["average_clustering"], 0.5) and np.allclose(bc, 0.5)


if __name__ == "__main__":
    # the multi-process betweenness must equal networkx's own result, including on a graph that is not strongly connected
    G = nx.gnp_random_graph(300, 0.012, seed=5, directed=True)
    reference = nx.betweenness_centrality(G, normalized=True)
    assert np.allclose(betweenness(G, workers=3), [reference[v] for v in G], rtol=1e-10, atol=1e-15)
    assert max(reference.values()) > 0 and not nx.is_strongly_connected(G)
    print("python tests passed")
