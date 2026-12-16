# SPDX-License-Identifier: GPL-3.0-or-later
"""Matched training protocols for the full Litwin-Kumar and Doiron network."""

from pathlib import Path
import sys

import numpy as np

# Share the original simulator, its random tables and the authors' snapshot.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assembly_reproduction"))
import simulate as model


ROUNDS = 20
WARMUP_MS = 10_000
CONDITIONS = ("original", "timing", "recruit40")


def recruit_members(members, rounds, count=40):
    """Rotate exclusive members out and originally unstimulated neurons in."""
    # The author's table uses one-based neuron IDs and -1 for unused slots.
    ids = members[members > 0]
    memberships = np.bincount(ids, minlength=model.NE + 1)
    rng = np.random.default_rng([model.SEED, 174])
    positions = [rng.permutation(np.flatnonzero((group > 0) & (memberships[group] == 1)))
                 for group in members]
    unseen = np.setdiff1d(np.arange(1, model.NE + 1), ids)
    unseen = np.random.default_rng([model.SEED, 175]).permutation(unseen)
    per_round = len(members) * count
    if per_round > len(unseen) or any(len(pos) < count for pos in positions):
        raise ValueError("Insufficient eligible neurons for recruitment")

    slots = np.tile(members, (rounds, 1))
    for epoch in range(rounds):
        recruits = unseen[(epoch * per_round + np.arange(per_round)) % len(unseen)]
        recruits = recruits.reshape(len(members), count)
        for group, eligible in enumerate(positions):
            removed = eligible[(epoch * count + np.arange(count)) % len(eligible)]
            slots[epoch * len(members) + group, removed] = recruits[group]
    return slots


def train(condition, folder, rounds=ROUNDS):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    folder.mkdir(parents=True, exist_ok=False)
    weights, members = model.read_network(model.AUTHOR)
    # Keep the wiring and reset the two plastic populations, as in Fig. 2 training.
    for block, value in ((weights[:model.NE, :model.NE], 2.76),
                         (weights[model.NE:, :model.NE], 48.7)):
        block[block > 0] = value

    n_slots = rounds * len(members)
    slot_members = None
    if condition == "recruit40":
        slot_members = recruit_members(members, rounds)
        np.save(folder / "stimulus_members.npy", slot_members, allow_pickle=False)

    # Independent per-position Poisson streams on the original 1 s clock.
    # The timing condition halves delivery times without redrawing spikes.
    gated = condition == "timing"
    rng = np.random.default_rng([model.SEED, 139])
    states = rng.bit_generator.random_raw((n_slots, members.shape[1], 4))
    counts = np.zeros(states.shape[:2], dtype=np.int32)
    pulses = (0.5 if gated else 1.0, gated, states, counts)
    model.sim("training", folder, weights, members, [], model.read_rng(None),
              WARMUP_MS + n_slots * model.SLOT_MS, WARMUP_MS, [],
              progress=len(members) * model.SLOT_MS, pulse_training=pulses,
              slot_members=slot_members)
    np.save(folder / "stimulus_counts.npy", counts, allow_pickle=False)
    model.write_weights(folder, weights)
    return counts
