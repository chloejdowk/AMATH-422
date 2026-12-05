"""Score paired strong E-to-E graphs using directed degree-matched nulls."""

import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from threadpoolctl import threadpool_limits


PAIR_KEYS = (
    "src", "dst", "pre", "groups", "repeats", "noise_amplitude", "mark_count",
    "high_count", "scale", "sharing", "tau_exc_ms", "stimulus_counts", "slow_decay_ms",
)
N_NULL = 32


@njit(cache=True)
def degree_shuffle(graph, sources, destinations, rng):
    """Swap edge destinations while preserving every node's in- and out-degree."""
    destinations = destinations.copy()
    graph = graph.copy()
    edge_count = len(destinations)
    accepted = 0
    for _ in range(500 * edge_count):
        i, j = rng.integers(0, edge_count), rng.integers(0, edge_count)
        u, x = sources[i], sources[j]
        v, y = destinations[i], destinations[j]
        if u == y or x == v or graph[u, y] or graph[x, v]:
            continue
        graph[u, v] = False
        graph[x, y] = False
        graph[u, y] = True
        graph[x, v] = True
        destinations[i], destinations[j] = y, v
        accepted += 1
        if accepted == 5 * edge_count:
            break
    return graph, accepted


def graph_metrics(graph):
    """Compute mean Fagiolo clustering and global efficiency across ordered pairs."""
    n = len(graph)
    adj = graph.astype(np.float32)
    sym = adj + adj.T
    degree = sym.sum(axis=1, dtype=float)
    denominator = 2 * (degree * (degree - 1) - 2 * (graph & graph.T).sum(axis=1))
    triangles = np.einsum("ij,ij->i", sym @ sym, sym, dtype=float)
    clustering = np.divide(triangles, denominator, out=np.zeros(n), where=denominator > 0).mean()
    distances = shortest_path(csr_matrix(graph), directed=True, unweighted=True, method="D")
    np.fill_diagonal(distances, np.inf)
    efficiency = (1 / distances).sum() / (n * (n - 1))
    return clustering, efficiency, distances


def matched_null(graph, sources, destinations, seed, density):
    in_degree, out_degree = graph.sum(axis=0), graph.sum(axis=1)
    values = []
    for index in range(N_NULL):
        rng = np.random.default_rng([seed, int(density * 100), index, 5])
        null, swaps = degree_shuffle(graph, sources, destinations, rng)
        if swaps != 5 * len(sources):
            raise RuntimeError("Degree shuffle did not reach its swap budget")
        np.testing.assert_array_equal(null.sum(axis=0), in_degree)
        np.testing.assert_array_equal(null.sum(axis=1), out_degree)
        clustering, efficiency, _ = graph_metrics(null)
        values.append((clustering, efficiency))
    return np.mean(values, axis=0)


def triangle_count(graph, cells):
    """Count each triangle in a group once, allowing either edge direction."""
    subgraph = graph[np.ix_(cells, cells)]
    adj = (subgraph | subgraph.T).astype(np.int64)
    return int(np.sum((adj @ adj) * adj) // 6)


def score_seed(run_dir, seed, conditions, densities):
    name = f"seed{seed}_stimulus.npz"
    rows = []
    with np.load(run_dir / conditions[0].name / name) as reference:
        src, dst, groups = (reference[key] for key in ("src", "dst", "groups"))
        n = groups.shape[1]
        targeted = groups.any(axis=0)
        group_cells = [np.flatnonzero(group) for group in groups]
        shares_group = groups.astype(np.int16).T @ groups.astype(np.int16) > 0
        shared = shares_group[src, dst]
        cross = targeted[:, None] & targeted[None, :] & ~shares_group
        tie = np.random.default_rng([seed, 4]).random(len(src))
        expected_members = np.tile(groups, (6, 1))
        for condition in conditions:
            with np.load(run_dir / condition.name / name) as data:
                for key in PAIR_KEYS:
                    np.testing.assert_array_equal(data[key], reference[key], err_msg=f"{condition.name}: {key}")
                expected_settings = dict(
                    seed=seed, repeats=6, n_exc=800, stimulus_timing=condition.timing,
                    stimulus_contrast=0.9 if condition.timing == "shared" else 0.0,
                    ee_plasticity_bias=condition.bias, main_stimulus_ms=condition.duration_ms,
                    slow_fraction=0.0, bridge_order="none",
                )
                for key, expected in expected_settings.items():
                    np.testing.assert_equal(data[key].item(), expected, err_msg=f"{condition.name}: {key}")
                # Snapshots made before the delay control used a zero-offset learning window.
                np.testing.assert_equal(int(data.get("ee_window_delay_ms", 0)), condition.delay_ms)
                np.testing.assert_array_equal(data["stimulus_counts"] > 0, expected_members)
                weights = data["after_round"]
                if weights.shape != (6, len(src)) or not np.all(np.isfinite(weights) & (weights > 0)):
                    raise ValueError(f"Invalid weight snapshots for {condition.name}, seed {seed}")
                e_hz, i_hz = data["rates_hz"][1]
                np.testing.assert_allclose(data["train_spikes_exc"].mean() / (80 * len(weights)), e_hz)

            weight_ratio = weights[:, shared].mean(axis=1) / weights[:, ~shared].mean(axis=1)
            rank = np.lexsort((tie, -weights[-1]))
            for density in densities:
                edge_count = round(density * n * (n - 1))
                if not 0 < edge_count <= len(rank):
                    raise ValueError(f"Density {density} is outside the available edge range")
                idx = rank[:edge_count]
                s, t = src[idx], dst[idx]
                graph = np.zeros((n, n), dtype=bool)
                graph[s, t] = True
                clustering, efficiency, paths = graph_metrics(graph)
                c_null, e_null = matched_null(graph, s, t, seed, density)
                finite = np.isfinite(paths)
                rows.append(dict(
                    seed=seed, condition=condition.name, density=density, round_count=len(weights),
                    C=clustering, efficiency=efficiency, reach=finite.sum() / (n * (n - 1)),
                    path=paths[finite].mean(),
                    untrained_to_target=finite[np.ix_(~targeted, targeted)].mean(),
                    C_null=c_null, efficiency_null=e_null,
                    C_ratio=clustering / c_null, efficiency_ratio=efficiency / e_null,
                    cross_reach=finite[cross].mean(), cross_strong_edges=int(cross[s, t].sum()),
                    shared_weight_ratio=weight_ratio[-1], shared_weight_round1=weight_ratio[0],
                    shared_strong_fraction=shared[idx].mean(),
                    triangles_per_group=np.mean([triangle_count(graph, cells) for cells in group_cells]),
                    E_Hz=e_hz, I_Hz=i_hz,
                ))
            print(f"Analyzed {condition.name}, seed {seed}", flush=True)
    return rows


def write_scores(run_dir, seeds, conditions, densities, workers):
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(score_seed, run_dir, seed, conditions, densities) for seed in seeds]
        rows = [row for job in jobs for row in job.result()]
    destination = run_dir / "results.csv"
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(destination)
