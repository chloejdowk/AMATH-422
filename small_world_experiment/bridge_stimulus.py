"""Select directed two-hop routes for a matched bridge-order intervention."""

import numpy as np


def select_bridges(wiring, groups, seed):
    """Use the untrained binary graph to assign source, relay, and target cells."""
    n_groups, n_cells = groups.shape
    roles = np.zeros((n_groups, n_cells), dtype=np.int8)
    available = ~groups.any(axis=0)
    rng = np.random.default_rng([seed, 88])
    routes = []

    for a in range(n_groups):
        b = (a + 7) % n_groups
        left = np.flatnonzero(groups[a] & ~groups[b])
        right = np.flatnonzero(groups[b] & ~groups[a])
        pool = np.flatnonzero(available)
        n_in = wiring[np.ix_(left, pool)].sum(axis=0)
        n_out = wiring[np.ix_(pool, right)].sum(axis=1)
        eligible = (n_in >= 3) & (n_out >= 3)
        order = np.lexsort((rng.random(len(pool)), -(n_in * n_out)))
        relays = pool[order[eligible[order]][:3]]
        if len(relays) < 3:
            raise ValueError(f"Stimulus group {a} has fewer than three unused two-hop relays to group {b}.")
        for relay in relays:
            before = rng.choice(left[wiring[left, relay]], 3, replace=False)
            after = rng.choice(right[wiring[relay, right]], 3, replace=False)
            roles[a, before] = 1
            roles[a, relay] = 2
            roles[a, after] = 3
            routes.extend((a, source, relay, target) for source, target in zip(before, after))
        available[relays] = False

    return roles, np.asarray(routes, dtype=np.int32)
