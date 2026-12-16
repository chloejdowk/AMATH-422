# SPDX-License-Identifier: GPL-3.0-or-later
# Model based on the Julia implementation of Ashok Litwin-Kumar (2014).
"""Run the 5,000-neuron model with the author Julia simulator's update order."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import math
import os
from pathlib import Path
import time
import traceback

from numba import njit
import numpy as np
from snapshot import AUTHOR, read_author_snapshot


N = 5000
NE = 4000
DT = 0.1
SEED = 422
RNG_TABLES = Path(__file__).with_name("julia_exponential_tables.npz")
STIMULUS_MS = 1000
SLOT_MS = 4000
STIMULUS_KHZ = 8.0


def seed_state(seed):
    """Julia 1.10 hashes the little-endian UInt32 seed words with SHA-256."""
    words = max(1, (seed.bit_length() + 31) // 32)
    digest = hashlib.sha256(seed.to_bytes(4 * words, "little")).digest()
    return np.frombuffer(digest, dtype="<u8").copy()


@njit(cache=True, inline="always")
def random_word(state):
    # Xoshiro256++ used by the Julia 1.10 scalar TaskLocalRNG.
    s0, s1, s2, s3 = state
    total = s0 + s3
    result = ((total << np.uint64(23)) | (total >> np.uint64(41))) + s0
    middle = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    state[0] = s0 ^ s3
    state[1] = s1 ^ s2
    state[2] = s2 ^ middle
    state[3] = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    return result


@njit(cache=True, inline="always")
def uniform(state):
    return float(random_word(state) >> np.uint64(11)) * (2.0 ** -53)


@njit(cache=True)
def bulk_uniform(state, size):
    """Reproduce Julia 1.10's column-major array initialization stream."""
    values = np.empty(size)
    bulk = size - size % 8
    if bulk:
        # Seed the eight virtual Xoshiro generators in Julia's state-word order.
        salts = (np.uint64(0x02011ce34bce797f), np.uint64(0x5a94851fb48a6e05),
                 np.uint64(0x3688cf5d48899fa7), np.uint64(0x867b4bb4c42e5661))
        streams = np.empty((8, 4), dtype=np.uint64)
        for word in range(4):
            for lane in range(8):
                streams[lane, word] = salts[word] * random_word(state)
        for first in range(0, bulk, 8):
            for lane in range(8):
                values[first + lane] = uniform(streams[lane])
    for i in range(bulk, size):
        values[i] = uniform(state)
    return values


def make_network(seed=SEED, initial_ee=2.76):
    state = seed_state(seed)
    mask = bulk_uniform(state, N * N).reshape(N, N).T < 0.2
    weights = mask.astype(np.float64, order="F")
    weights[:NE, :NE] *= initial_ee
    weights[:NE, NE:] *= 1.27
    weights[NE:, :NE] *= 48.7
    weights[NE:, NE:] *= 16.2
    np.fill_diagonal(weights, 0.0)

    members = np.full((20, 300), -1, dtype=np.int64)
    for group in members:
        chosen = np.flatnonzero(bulk_uniform(state, NE) < 0.05) + 1
        group[:len(chosen)] = chosen
    return weights, members


@njit(cache=True)
def exponential(state, thresholds, widths, densities):
    # Inverse tail and rejection step match Julia's unit Ziggurat sampling.
    while True:
        bits = random_word(state) >> np.uint64(12)
        index = int(bits & np.uint64(255))
        value = float(bits) * widths[index]
        if bits < thresholds[index]:
            return value
        if index == 0:
            return 7.69711747013105 - math.log(uniform(state))
        if (densities[index - 1] - densities[index]) * uniform(state) + densities[index] < math.exp(-value):
            return value


@njit(cache=True)
def rng_sample(count, state, thresholds, widths, densities):
    values = np.empty(count)
    for i in range(0, count, 2):
        values[i] = uniform(state)
        values[i + 1] = exponential(state, thresholds, widths, densities)
    return values


def read_rng(directory):
    names = (("thresholds", "<u8"), ("widths", "<f8"), ("densities", "<f8"))
    if directory is None:
        with np.load(RNG_TABLES) as archive:
            tables = tuple(archive[name] for name, _ in names)
    else:
        tables = tuple(np.fromfile(directory / f"ziggurat_{name}.bin", dtype=dtype)
                       for name, dtype in names)
    if any(len(table) != 256 for table in tables):
        raise ValueError("Expected three 256-entry Julia Ziggurat tables")
    return tables


def read_network(directory, weights_name="weights.bin", members_name="members.bin"):
    if directory.is_file():
        on_disk_weights, on_disk_members = read_author_snapshot(directory)
        weights, members = on_disk_weights.T, on_disk_members.T
    else:
        weights = np.fromfile(directory / weights_name, dtype="<f8").reshape(N, N).T
        members = np.fromfile(directory / members_name, dtype="<i8").reshape(300, 20).T
    if (weights.shape, members.shape) != ((N, N), (20, 300)):
        raise ValueError("Expected the original 5,000-neuron network and membership table")
    if not np.all((members == -1) | ((members >= 1) & (members <= NE))):
        raise ValueError("Invalid assembly membership")
    if np.any(weights.diagonal()) or weights[:NE, NE:].max() >= 2 or weights[NE:, :NE].max() <= 40:
        raise ValueError("Unexpected weight orientation or diagonal")
    return weights, members


def sparsity(weights):
    """Build adjacency pointers ordered identically to the Julia iteration."""
    row, destinations = np.nonzero(weights)
    out_ptr = np.searchsorted(row, np.arange(N + 1))
    out_end_e = out_ptr[:-1] + np.bincount(row[destinations < NE], minlength=N)
    col, sources = np.nonzero(weights.T)
    in_ptr = np.searchsorted(col, np.arange(NE + 1))
    in_end_e = in_ptr[:-1] + np.bincount(col[sources < NE], minlength=N)[:NE]
    return destinations.astype(np.int32), out_ptr, out_end_e, sources.astype(np.int32), in_ptr, in_end_e


def stimulation(stim, members, n_steps):
    events = {}
    for group, start, stop, drive in stim:
        if not 0 <= group < len(members) or not 0 < start < stop or drive <= 0:
            raise ValueError("Invalid stimulus")
        for ms, diff in ((start, drive), (stop, -drive)):
            step = round(ms / DT)
            if not math.isclose(ms, step * DT):
                raise ValueError("Stimulus times must align with the integration step")
            if step <= n_steps:
                events.setdefault(step, []).append((group, diff))
    steps = []
    groups = []
    deltas = []
    for step, changes in sorted(events.items()):
        for group, delta in changes:
            steps.append(step)
            groups.append(group)
            deltas.append(delta)
    return np.asarray(steps, dtype=np.int64), np.asarray(groups, dtype=np.int64), np.asarray(deltas, dtype=np.float64)


@njit(cache=True, inline="always")
def stimulus_pulses_until(next_pulse, end_ms, state, thresholds, widths, densities):
    count = 0
    while next_pulse < end_ms:
        count += 1
        next_pulse += exponential(state, thresholds, widths, densities) / STIMULUS_KHZ
    return next_pulse, count


@njit(cache=True)
def integrate(weights, members, edges, events, state, tables, record, delay, istdp, normalize,
              progress_steps, pulse_training=None, slot_members=None):
    destinations, out_ptr, out_end_e, sources, in_ptr, in_end_e = edges
    event_steps, event_groups, event_deltas = events
    thresholds, widths, densities = tables
    steps = len(record)

    voltage = np.empty(N)
    next_external = np.empty(N)
    drive = np.empty(N)
    initial_ee_sum = np.zeros(NE)
    for cell in range(N):
        voltage[cell] = -60.0 + 8.0 * uniform(state)
        drive[cell] = 4.5 if cell < NE else 2.25
        next_external[cell] = exponential(state, thresholds, widths, densities) / drive[cell]
        if cell < NE:
            for edge in range(in_ptr[cell], in_end_e[cell]):
                initial_ee_sum[cell] += weights[sources[edge], cell]

    v_threshold = np.full(N, -52.0)
    adaptation = np.full(NE, 40.0)
    last_spike = np.full(N, -100.0)
    i_trace = np.zeros(N)
    u_trace = np.zeros(NE)
    v_trace = np.zeros(NE)
    x_trace = np.zeros(NE)
    e_rise, e_decay = np.zeros(N), np.zeros(N)
    i_rise, i_decay = np.zeros(N), np.zeros(N)
    e_prev, e_next = np.zeros(N), np.zeros(N)
    i_prev, i_next = np.zeros(N), np.zeros(N)
    counts = np.zeros(N, dtype=np.int64)
    exc_bins = np.zeros((steps + 999) // 1000, dtype=np.int64)
    spike_rows = np.empty((8192, 2), dtype=np.int32)
    n_spikes = 0
    event = 0

    if pulse_training is not None:
        scale, gate, pulse_states, pulse_counts = pulse_training
        first_training_step = round(delay / DT) + 1
        slot_steps = round(SLOT_MS / DT)
        learning_steps = round(STIMULUS_MS / DT)
        pulse_steps = round(STIMULUS_MS * scale / DT)
        next_pulse = np.empty(members.shape[1])

    for step in range(1, steps + 1):
        now = step * DT
        e_next[:] = 0.0
        i_next[:] = 0.0

        while event < len(event_steps) and event_steps[event] == step:
            for member in members[event_groups[event]]:
                if member > 0:
                    drive[member - 1] += event_deltas[event]
            event += 1

        ee_gain = 1.0
        if pulse_training is not None and step >= first_training_step:
            slot, offset = divmod(step - first_training_step, slot_steps)
            if slot < len(pulse_states):
                if gate:
                    ee_gain = 4.0 if offset < learning_steps else 0.0
                if offset < pulse_steps:
                    group = members[slot % len(members)] if slot_members is None else slot_members[slot]
                    # Compare with bins in the original 1 s clock. Each protocol uses
                    # the same pulse stream per slot and member position.
                    end_ms = STIMULUS_MS if offset + 1 == pulse_steps else (offset + 1) * DT / scale
                    for member_index, member in enumerate(group):
                        if member < 1:
                            continue
                        pulse_state = pulse_states[slot, member_index]
                        if offset == 0:
                            next_pulse[member_index] = exponential(
                                pulse_state, thresholds, widths, densities,
                            ) / STIMULUS_KHZ
                        next_pulse[member_index], count = stimulus_pulses_until(
                            next_pulse[member_index], end_ms, pulse_state, thresholds, widths, densities,
                        )
                        if count:
                            e_prev[member - 1] += count * 1.78
                            pulse_counts[slot, member_index] += count

        if normalize and step % 200 == 0:
            for post in range(NE):
                first, last = in_ptr[post], in_end_e[post]
                if first == last:
                    continue
                current = 0.0
                for edge in range(first, last):
                    current += weights[sources[edge], post]
                adjustment = (current - initial_ee_sum[post]) / (last - first)
                for edge in range(first, last):
                    pre = sources[edge]
                    weights[pre, post] = min(21.4, max(1.78, weights[pre, post] - adjustment))

        plastic = now > delay
        record_spikes = record[step - 1]
        n_exc = 0
        for cell in range(N):
            is_exc = cell < NE
            spiked = False
            i_trace[cell] -= DT * i_trace[cell] / 20.0

            external_weight = 1.78 if is_exc else 1.27
            while now > next_external[cell]:
                next_external[cell] += exponential(state, thresholds, widths, densities) / drive[cell]
                e_prev[cell] += external_weight

            e_rise[cell] += -DT * e_rise[cell] / 1.0 + e_prev[cell]
            e_decay[cell] += -DT * e_decay[cell] / 6.0 + e_prev[cell]
            i_rise[cell] += -DT * i_rise[cell] / 0.5 + i_prev[cell]
            i_decay[cell] += -DT * i_decay[cell] / 2.0 + i_prev[cell]

            if is_exc:
                v_threshold[cell] += DT * (-52.0 - v_threshold[cell]) / 30.0
                adaptation[cell] += DT * (4.0 * (voltage[cell] + 70.0) - adaptation[cell]) / 150.0
                u_trace[cell] += DT * (voltage[cell] - u_trace[cell]) / 10.0
                v_trace[cell] += DT * (voltage[cell] - v_trace[cell]) / 7.0
                x_trace[cell] -= DT * x_trace[cell] / 15.0

            if now > last_spike[cell] + 1.0:
                ge = (e_decay[cell] - e_rise[cell]) / 5.0
                gi = (i_decay[cell] - i_rise[cell]) / 1.5
                v = voltage[cell]
                current_e = ge * (0.0 - v) / 300.0
                current_i = gi * (-75.0 - v) / 300.0
                if is_exc:
                    dv = ((-70.0 - v + 2.0 * math.exp((v - v_threshold[cell]) / 2.0)) / 20.0
                          + current_e + current_i - adaptation[cell] / 300.0)
                    voltage[cell] += DT * dv
                    spiked = voltage[cell] > 20.0
                    if spiked:
                        adaptation[cell] += 0.805
                else:
                    voltage[cell] += DT * ((-62.0 - v) / 20.0 + current_e + current_i)
                    spiked = voltage[cell] > -52.0

                if spiked:
                    voltage[cell] = -60.0
                    last_spike[cell] = now
                    counts[cell] += 1
                    if record_spikes:
                        if n_spikes == len(spike_rows):
                            expanded = np.empty((2 * n_spikes, 2), dtype=np.int32)
                            expanded[:n_spikes] = spike_rows
                            spike_rows = expanded
                        spike_rows[n_spikes, 0] = step
                        spike_rows[n_spikes, 1] = cell + 1
                        n_spikes += 1
                    i_trace[cell] += 1.0
                    if is_exc:
                        n_exc += 1
                        x_trace[cell] += 1.0 / 15.0
                        v_threshold[cell] = -42.0
                    forward = e_next if is_exc else i_next
                    for edge in range(out_ptr[cell], out_ptr[cell + 1]):
                        post = destinations[edge]
                        forward[post] += weights[cell, post]

            # In this model synapses update immediately in neuron order.
            # Earlier neurons see the old traces for neurons later in this step.
            if plastic and spiked:
                if istdp:
                    if is_exc:
                        for edge in range(in_end_e[cell], in_ptr[cell + 1]):
                            pre = sources[edge]
                            weights[pre, cell] = min(243.0, weights[pre, cell] + i_trace[pre])
                    else:
                        for edge in range(out_ptr[cell], out_end_e[cell]):
                            post = destinations[edge]
                            new_weight = weights[cell, post] + (i_trace[post] - 0.12)
                            weights[cell, post] = min(243.0, max(48.7, new_weight))
                if is_exc and ee_gain > 0.0:
                    for edge in range(out_ptr[cell], out_end_e[cell]):
                        post = destinations[edge]
                        if u_trace[post] > -70.0:
                            depression = 0.0008 * (u_trace[post] + 70.0) * ee_gain
                            weights[cell, post] = max(1.78, weights[cell, post] - depression)

            if plastic and is_exc and voltage[cell] > -49.0 and v_trace[cell] > -70.0 and ee_gain > 0.0:
                for edge in range(in_ptr[cell], in_end_e[cell]):
                    pre = sources[edge]
                    potentiation = DT * 0.0014 * x_trace[pre] * (voltage[cell] + 49.0) * (v_trace[cell] + 70.0)
                    weights[pre, cell] = min(21.4, weights[pre, cell] + potentiation * ee_gain)

        exc_bins[(step - 1) // 1000] += n_exc
        e_prev, e_next = e_next, e_prev
        i_prev, i_next = i_next, i_prev
        if step % progress_steps == 0 or step == steps:
            print("sim_ms=", now, "E_mean_Hz=", 1000.0 * counts[:NE].sum() / (NE * now))

    return spike_rows[:n_spikes], counts, exc_bins


def sim(name, root, weights, members, stimulus, tables, duration, delay, windows,
        inhibitory_stdp=True, normalize=True, progress=0, seed=SEED, pulse_training=None,
        slot_members=None):
    started = time.monotonic()
    print(f"Condition={name} N={N} E={NE} seed={seed} duration_ms={duration} "
          f"iSTDP={inhibitory_stdp} normalize={normalize}", flush=True)
    n_steps = round(duration / DT)
    record = np.zeros(n_steps, dtype=np.bool_)
    for start, stop in windows:
        if not 0 <= start <= stop <= duration:
            raise ValueError("Recording window is outside the simulation")
        record[max(1, round(start / DT)) - 1:round(stop / DT)] = True
    spikes, counts, bins = integrate(
        weights, members, sparsity(weights), stimulation(stimulus, members, n_steps),
        seed_state(seed), tables, record, delay, inhibitory_stdp, normalize,
        round(progress / DT) if progress else n_steps, pulse_training, slot_members,
    )
    spikes.astype("<i4", copy=False).tofile(root / f"{name}_spikes.bin")
    counts.astype("<i8", copy=False).tofile(root / f"{name}_counts.bin")
    bins.astype("<i8", copy=False).tofile(root / f"{name}_bins.bin")
    print(f"Recorded {len(spikes)} spikes in {time.monotonic() - started:.1f} wall seconds", flush=True)
    return spikes


def schedule(duration):
    return [(i % 20, start, start + 1000, 8.0)
            for i, start in enumerate(range(10000, 10000 + duration, 4000))]


def write_weights(root, weights):
    weights.T.astype("<f8", copy=False).tofile(root / "trained_weights.bin")


def fixture_seed(directory):
    metadata = directory / "fig1_seed.txt"
    return int(metadata.read_text().strip()) if metadata.exists() else SEED


def verify(root, inputs, tables):
    seed = fixture_seed(inputs)
    sample = np.fromfile(inputs / "rng_expected.bin", dtype="<f8")
    actual = rng_sample(len(sample), seed_state(seed), *tables)
    np.testing.assert_allclose(actual, sample, rtol=1e-15, atol=1e-15)
    weights, members = read_network(inputs, "fig1_initial_weights.bin", "fig1_members.bin")
    spikes = sim("verify", root, weights, members, [(0, 1200, 1600, 8.0)], tables,
                 2000, 1000, [(0, 2000)], seed=seed)
    expected = np.fromfile(inputs / "verify_expected_spikes.bin", dtype="<i4").reshape(-1, 2)
    np.testing.assert_array_equal(spikes, expected)
    reference = np.memmap(inputs / "verify_expected_weights.bin", dtype="<f8", mode="r", shape=(N, N)).T
    max_error = 0.0
    for first in range(0, N, 250):
        actual_block = weights[:, first:first + 250]
        expected_block = reference[:, first:first + 250]
        np.testing.assert_allclose(actual_block, expected_block, rtol=0, atol=1e-10)
        max_error = max(max_error, float(np.max(np.abs(actual_block - expected_block))))
    print(f"PASS Across Julia and Python, {len(spikes)} spike events match exactly; "
          f"max weight difference is {max_error:.3g} pF across {N*N} entries.", flush=True)


def run(mode, root, snapshot, parity):
    tables = read_rng(parity)
    if mode == "verify":
        verify(root, parity, tables)
        return
    if mode == "fig1":
        if parity is None:
            weights, members = make_network()
            seed = SEED
        else:
            weights, members = read_network(parity, "fig1_initial_weights.bin", "fig1_members.bin")
            seed = fixture_seed(parity)
        members.T.astype("<i8", copy=False).tofile(root / "members.bin")
        sim("fig1", root, weights, members, schedule(200000), tables, 212000, 10000,
            [(6000, 10000), (208000, 212000)], inhibitory_stdp=False, normalize=False, progress=10000,
            seed=seed)
        return

    after, members = read_network(snapshot)
    members.T.astype("<i8", copy=False).tofile(root / "members.bin")
    training = mode == "fig2-training"
    before = after.copy(order="F")
    for block, value in ((before[:NE, :NE], 2.76 if training else 2.86), (before[NE:, :NE], 48.7)):
        block[block > 0] = value
    probe = [(19, 13000, 14000, 8.0)]
    sim("before", root, before.copy(order="F"), members, probe, tables, 14000, 10000, [(10000, 14000)])
    if training:
        after = before
        sim("training", root, after, members, schedule(1600000), tables, 1610000, 10000, [], progress=80000)
        write_weights(root, after)
    sim("after", root, after, members, probe, tables, 14000, 10000, [(10000, 14000)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "fig1", "fig2-snapshot", "fig2-training"))
    parser.add_argument("output", type=Path)
    parser.add_argument("snapshot", type=Path, nargs="?", default=AUTHOR)
    parser.add_argument("parity", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "verify" and args.parity is None:
        parser.error("verify needs the paired Julia reference directory as its last argument")
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "status.txt"
    if marker.exists():
        raise SystemExit(f"Run already completed: {args.output}")
    with (args.output / "run.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            print(f"backend=Python mode={args.mode} pid={os.getpid()}", flush=True)
            try:
                run(args.mode, args.output, args.snapshot, args.parity)
                marker.write_text("PASS\n", encoding="utf-8")
            except Exception:
                traceback.print_exc()
                raise
