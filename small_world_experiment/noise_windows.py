import numpy as np


def make_windows(groups, repeats, seed, mode):
    """Fix eight recipients per group and balance the sign over each presentation."""
    if mode not in ("local", "private", "bridge"):
        raise ValueError(f"Unknown window schedule: {mode}")
    if np.any(groups.sum(axis=1) < 8):
        raise ValueError("Each stimulus group needs at least eight cells for these schedules.")
    rng = np.random.default_rng([seed, 61])
    members = np.array([rng.choice(np.flatnonzero(g), 8, replace=False) for g in groups],
                       dtype=np.int32)
    if mode == "bridge":
        # Random ring over groups: two neighboring groups share each outsider.
        eligible = np.flatnonzero(~groups.any(axis=0))
        if len(eligible) < len(groups):
            raise ValueError("The bridge schedule needs one untargeted cell per group.")
        outsiders = rng.choice(eligible, len(groups), replace=False)
        order = rng.permutation(len(groups))
        members[order, -2] = outsiders
        members[order, -1] = np.roll(outsiders, 1)
    signs = np.tile(np.array([-1, 1], dtype=np.int8), 25)
    schedule_rng = np.random.default_rng([seed, 62])
    windows = np.empty((repeats * len(groups), 50, 8), dtype=np.int8)
    for slot in range(len(windows)):
        windows[slot] = schedule_rng.permutation(signs)[:, None]
    if mode == "private":
        private_rng = np.random.default_rng([seed, 63])
        for slot in windows:
            for k in range(1, 8):
                slot[:, k] = private_rng.permutation(signs)
    assert np.all(windows.sum(axis=1) == 0)
    return members, windows
