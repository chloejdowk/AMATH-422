# SPDX-License-Identifier: GPL-3.0-or-later
# Model equations and update order adapted from Ashok Litwin-Kumar's 2014 Julia code.
"""Reduced-size spiking-network pilot based on Litwin-Kumar and Doiron (2014)."""

import argparse
import time
from pathlib import Path

import numpy as np
from numba import njit

DT_MS = 0.1
EXC_RISE_MS = 1.0
EXC_DECAY_MS = 6.0
DEFAULT_SLOW_DECAY_MS = 30.0
N_GROUPS = 20
CYCLE_STEPS = 800_000
PULSE_STEPS = 10_000
SLOT_STEPS = 40_000
WARMUP_STEPS = 10_000
REST_STEPS = 20_000
STIMULUS_PERIOD_MS = 40.0
BRIDGE_START_STEP = 8000
BRIDGE_SEGMENT_STEPS = 120


@njit(cache=True)
def fill_stimulus_bins(bins, rng, drive_khz, contrast, phase_ms, time_scale=1.0):
    """Warp one homogeneous pulse stream into alternating 20 ms rate windows."""
    bins[:] = 0
    duration = len(bins) * DT_MS
    half = STIMULUS_PERIOD_MS / 2
    high_boundary = half * (1 + contrast)
    event = rng.exponential() / drive_khz
    while event < duration:
        period_start = np.floor(event / STIMULUS_PERIOD_MS) * STIMULUS_PERIOD_MS
        phase_in_period = event - period_start
        if phase_in_period < high_boundary:
            arrival = period_start + phase_in_period / (1 + contrast)
        else:
            arrival = period_start + half + (phase_in_period - high_boundary) / (1 - contrast)
        arrival = ((arrival + phase_ms) % duration) * time_scale
        bins[min(int(arrival / DT_MS), len(bins) - 1)] += 1
        event += rng.exponential() / drive_khz


@njit(cache=True)
def add_bridge_bursts(bins, rng, drive_khz, role, order):
    """Supply four equal-dose bursts with 8 ms between consecutive roles."""
    offset = BRIDGE_START_STEP + (role - 1 if order == 1 else 3 - role) * 80
    for start in range(offset, len(bins) - BRIDGE_SEGMENT_STEPS + 1, 500):
        count = rng.poisson(BRIDGE_SEGMENT_STEPS * DT_MS * drive_khz)
        for _ in range(count):
            bins[start + rng.integers(0, BRIDGE_SEGMENT_STEPS)] += 1


@njit(cache=True)
def simulate(
    weights, destinations, sources, outgoing, incoming_edges, incoming,
    ee_targets, groups, initial_voltage, baseline_rng, pulse_rng,
    repeats, drive_khz, noise_amplitude, amplitude_rng, members, windows, tau_exc,
    slow_fraction, slow_decay_ms, stimulus_contrast, stimulus_phases, ee_plasticity_bias,
    bridge_roles, bridge_order, bridge_rng, main_stimulus_ms, ee_window_delay_steps, record_spikes,
):
    """Euler updates in cell order, using fixed sparse synapse indices."""
    n_exc, n = groups.shape[1], len(initial_voltage)
    scale = 4000.0 / n_exc
    voltage = initial_voltage.copy()
    threshold = np.full(n, -52.0)
    adaptation = np.full(n_exc, 40.0)
    refractory_until = np.zeros(n)
    low_u = np.zeros(n_exc)
    low_v = np.zeros(n_exc)
    x = np.zeros(n_exc)
    inhibition_trace = np.zeros(n)
    e_rise, e_decay = np.zeros(n), np.zeros(n)
    slow_rise, slow_decay = np.zeros(n_exc), np.zeros(n_exc)
    has_slow_excitation = slow_fraction > 0.0
    i_rise, i_decay = np.zeros(n), np.zeros(n)
    e_prev, e_next = np.zeros(n), np.zeros(n)
    i_prev, i_next = np.zeros(n), np.zeros(n)
    baseline_rate = np.full(n, 2.25)
    baseline_rate[:n_exc] = 4.5
    next_external = baseline_rng.exponential(1.0, n) / baseline_rate
    next_pulse = np.zeros(n_exc)
    pulse_members = np.zeros(n_exc, dtype=np.bool_)
    scheduled_stimulus = len(stimulus_phases) > 0
    uses_bridges = len(bridge_roles) > 0
    stimulus_time_scale = main_stimulus_ms / (PULSE_STEPS * DT_MS)
    stimulus_bins = np.empty((n_exc if scheduled_stimulus else 0, PULSE_STEPS), dtype=np.int32)
    stimulus_counts = np.zeros(stimulus_phases.shape, dtype=np.int32)

    initial_ee_sum = np.zeros(n_exc)
    for cell in range(n_exc):
        for j in range(incoming[cell], ee_targets[cell]):
            initial_ee_sum[cell] += weights[incoming_edges[j]]

    training_end = WARMUP_STEPS + repeats * CYCLE_STEPS
    checkpoints = np.empty((repeats, len(weights)))
    spike_stats = np.zeros((3, 2), dtype=np.int64)
    train_counts = np.zeros(n_exc, dtype=np.int64)
    spike_steps = []
    spike_cells = []
    mark_count = 0
    high_count = 0
    window_events = 0
    shared_marks = np.zeros(n_exc, dtype=np.int8)
    for step in range(1, training_end + REST_STEPS + 1):
        t = step * DT_MS
        training_step = step - WARMUP_STEPS - 1
        training = 0 <= training_step < repeats * CYCLE_STEPS
        plastic = step > WARMUP_STEPS
        stage = 0 if not plastic else (1 if training else 2)
        offset = training_step % SLOT_STEPS
        slot = training_step // SLOT_STEPS
        stimulus_window = training and offset < PULSE_STEPS
        pulse = stimulus_window and drive_khz > 0
        ee_gain = 1.0
        if training:
            # The one-second learning window can be moved without moving the stimulus.
            learning_window = ee_window_delay_steps <= offset < ee_window_delay_steps + PULSE_STEPS
            ee_gain += 3 * ee_plasticity_bias if learning_window else -ee_plasticity_bias
        # Final half of each stimulus: fifty 10-ms windows with preset pulse marks.
        structured = len(windows) > 0 and pulse and offset >= 5000
        if structured and offset % 100 == 0:
            window = (offset - 5000) // 100
            shared_marks[:] = 0
            for k in range(members.shape[1]):
                shared_marks[members[slot % N_GROUPS,k]] = windows[slot,window,k]
        if pulse and offset == 0:
            group = slot % N_GROUPS
            for cell in range(n_exc):
                role = bridge_roles[group, cell] if uses_bridges else 0
                pulse_members[cell] = groups[group, cell] or role != 0
                if groups[group, cell]:
                    if scheduled_stimulus:
                        fill_stimulus_bins(stimulus_bins[cell], pulse_rng, drive_khz,
                                           stimulus_contrast, stimulus_phases[slot, cell],
                                           stimulus_time_scale)
                    else:
                        next_pulse[cell] = t + pulse_rng.exponential() / drive_khz
                if role != 0:
                    if not groups[group, cell]:
                        stimulus_bins[cell, :] = 0
                    add_bridge_bursts(stimulus_bins[cell], bridge_rng, drive_khz, role, bridge_order)

        if step % 200 == 0:
            for cell in range(n_exc):
                start, end = incoming[cell], ee_targets[cell]
                if start == end:
                    continue
                exc_sum = 0.0
                for j in range(start, end):
                    exc_sum += weights[incoming_edges[j]]
                adjust = (exc_sum - initial_ee_sum[cell]) / (end - start)
                for j in range(start, end):
                    edge = incoming_edges[j]
                    weights[edge] = min(21.4, max(1.78, weights[edge] - adjust))

        e_next[:] = 0.0
        i_next[:] = 0.0
        for cell in range(n):
            is_exc = cell < n_exc
            inhibition_trace[cell] *= 0.995
            e_input = e_prev[cell] * scale
            i_input = i_prev[cell] * scale
            if has_slow_excitation and is_exc:
                # Split the recurrent E→E input before adding external pulses.
                slow_input = slow_fraction * e_input
                e_input -= slow_input
                slow_rise[cell] += -(DT_MS / EXC_RISE_MS) * slow_rise[cell] + slow_input
                slow_decay[cell] += -(DT_MS / slow_decay_ms) * slow_decay[cell] + slow_input
            external_weight = 1.78 if is_exc else 1.27
            while t > next_external[cell]:
                next_external[cell] += baseline_rng.exponential() / baseline_rate[cell]
                if is_exc and noise_amplitude > 0:
                    high = amplitude_rng.random() < 0.5
                    if structured and shared_marks[cell] != 0:
                        high = shared_marks[cell] > 0
                        window_events += 1
                    mark_count += 1
                    high_count += high
                    multiplier = 1 + noise_amplitude if high else 1 - noise_amplitude
                    e_input += external_weight * multiplier
                else:
                    e_input += external_weight
            if pulse and is_exc and pulse_members[cell]:
                if scheduled_stimulus:
                    count = stimulus_bins[cell, offset]
                    stimulus_counts[slot, cell] += count
                    e_input += count * external_weight
                else:
                    while t > next_pulse[cell]:
                        next_pulse[cell] += pulse_rng.exponential() / drive_khz
                        e_input += external_weight

            e_rise[cell] += -(DT_MS / EXC_RISE_MS) * e_rise[cell] + e_input
            e_decay[cell] += -(DT_MS / EXC_DECAY_MS) * e_decay[cell] + e_input
            i_rise[cell] += -0.2 * i_rise[cell] + i_input
            i_decay[cell] += -0.05 * i_decay[cell] + i_input
            v = voltage[cell]
            if is_exc:
                threshold[cell] += (0.1 / 30) * (-52 - threshold[cell])
                adaptation[cell] += (0.1 / 150) * (4 * (v + 70) - adaptation[cell])
                low_u[cell] += 0.01 * (v - low_u[cell])
                low_v[cell] += (0.1 / 7) * (v - low_v[cell])
                x[cell] *= 1 - 0.1 / 15

            spiked = False
            if t > refractory_until[cell]:
                g_exc = (e_decay[cell] - e_rise[cell]) / (EXC_DECAY_MS - EXC_RISE_MS)
                if has_slow_excitation and is_exc:
                    # Normalized kernels keep the conductance integral per spike fixed.
                    g_exc += (slow_decay[cell] - slow_rise[cell]) / (slow_decay_ms - EXC_RISE_MS)
                g_inh = (i_decay[cell] - i_rise[cell]) / 1.5
                synaptic = (-g_exc * v + g_inh * (-75 - v)) / 300.0
                if is_exc:
                    intrinsic = (-70 - v + 2 * np.exp((v - threshold[cell]) / 2)) / tau_exc[cell]
                    v += DT_MS * (intrinsic + synaptic - adaptation[cell] / 300)
                    spiked = v > 20
                else:
                    v += DT_MS * ((-62 - v) / 20 + synaptic)
                    spiked = v > -52
                if spiked:
                    v = -60
                    refractory_until[cell] = t + 1.0
                    spike_stats[stage, 0 if is_exc else 1] += 1
                    if record_spikes:
                        spike_steps.append(training_step)
                        spike_cells.append(cell)
                    inhibition_trace[cell] += 1
                    signal = e_next if is_exc else i_next
                    for edge in range(outgoing[cell], outgoing[cell + 1]):
                        signal[destinations[edge]] += weights[edge]
                    if is_exc:
                        if training:
                            train_counts[cell] += 1
                        threshold[cell] = -42
                        adaptation[cell] += 0.805
                        x[cell] += 1 / 15
                voltage[cell] = v

            if plastic and spiked:
                if is_exc:
                    for j in range(ee_targets[cell], incoming[cell + 1]):
                        edge = incoming_edges[j]
                        weights[edge] = min(243, weights[edge] + inhibition_trace[sources[edge]])
                    for edge in range(outgoing[cell], outgoing[cell + 1]):
                        target = destinations[edge]
                        if target >= n_exc:
                            break
                        if low_u[target] > -70 and ee_gain > 0:
                            depression = 0.0008 * (low_u[target] + 70) * ee_gain
                            weights[edge] = max(1.78, weights[edge] - depression)
                else:
                    for edge in range(outgoing[cell], outgoing[cell + 1]):
                        target = destinations[edge]
                        if target >= n_exc:
                            break
                        update = inhibition_trace[target] - 0.12
                        weights[edge] = min(243, max(48.7, weights[edge] + update))

            if plastic and is_exc and v > -49 and low_v[cell] > -70 and ee_gain > 0:
                gain = DT_MS * 0.0014 * (v + 49) * (low_v[cell] + 70) * ee_gain
                for j in range(incoming[cell], ee_targets[cell]):
                    edge = incoming_edges[j]
                    weights[edge] = min(21.4, weights[edge] + gain * x[sources[edge]])

        e_prev, e_next = e_next, e_prev
        i_prev, i_next = i_next, i_prev
        elapsed = step - WARMUP_STEPS
        if training and elapsed % CYCLE_STEPS == 0:
            checkpoints[elapsed // CYCLE_STEPS - 1] = weights

    return (checkpoints, weights, spike_stats, mark_count, high_count, window_events,
            train_counts, stimulus_counts, np.array(spike_steps, dtype=np.int32),
            np.array(spike_cells, dtype=np.int32))


def run_seed(n_exc, repeats, seed, output_dir, arms, noise_amplitude=0.0, sharing="independent",
             tau_sd=0.0, slow_fraction=0.0, slow_decay_ms=DEFAULT_SLOW_DECAY_MS,
             stimulus_timing="legacy", stimulus_contrast=0.5, ee_plasticity_bias=0.0,
             bridge_order="none", main_stimulus_ms=None, ee_window_delay_ms=0, record_spikes=False):
    max_stimulus_ms = int((PULSE_STEPS if bridge_order == "none" else BRIDGE_START_STEP) * DT_MS)
    if main_stimulus_ms is None:
        main_stimulus_ms = max_stimulus_ms
    if not 0 < main_stimulus_ms <= max_stimulus_ms:
        raise ValueError(f"Main stimulus must last between 1 and {max_stimulus_ms} ms.")
    if stimulus_timing == "legacy" and (bridge_order != "none" or main_stimulus_ms != PULSE_STEPS * DT_MS):
        raise ValueError("Bridge or compressed stimulation needs scheduled stimulus pulses.")
    if not 0 <= ee_window_delay_ms <= (SLOT_STEPS - PULSE_STEPS) * DT_MS:
        raise ValueError("The E-to-E learning window must fit within its stimulus slot.")
    ee_window_delay_steps = int(round(ee_window_delay_ms / DT_MS))
    n_inh = n_exc // 4
    n = n_exc + n_inh
    rng = np.random.default_rng(seed)
    mask = rng.random((n, n)) < 0.2
    np.fill_diagonal(mask, False)
    sources, destinations = (indices.astype(np.int32) for indices in np.nonzero(mask))
    initial = np.where(
        sources < n_exc,
        np.where(destinations < n_exc, 2.86, 1.27),
        np.where(destinations < n_exc, 48.7, 16.2),
    )
    outgoing = np.r_[0, np.bincount(sources, minlength=n).cumsum()]
    incoming_edges = np.argsort(destinations, kind="stable").astype(np.int32)
    incoming = np.r_[0, np.bincount(destinations, minlength=n).cumsum()]
    ee = (sources < n_exc) & (destinations < n_exc)
    exc_in_count = np.bincount(destinations[ee], minlength=n_exc)
    ee_targets = incoming[:n_exc] + exc_in_count
    groups = rng.random((N_GROUPS, n_exc)) < 0.05
    initial_voltage = rng.uniform(-60, -52, n)
    z = np.random.default_rng([seed, 71]).standard_normal(n_exc)
    tau_exc = 20.0 + tau_sd * (z - z.mean()) / z.std()
    if not np.all(tau_exc > 0):
        raise ValueError("Membrane time constants must all be positive for this draw.")
    ee_src, ee_dst = sources[ee], destinations[ee]
    members = np.empty((0,0), dtype=np.int32)
    windows = np.empty((0,0,0), dtype=np.int8)
    if sharing != "independent":
        from noise_windows import make_windows
        members, windows = make_windows(groups, repeats, seed, sharing)
    stimulus_phases = np.zeros((0 if stimulus_timing == "legacy" else repeats * N_GROUPS, n_exc))
    if stimulus_timing == "private":
        stimulus_phases[:] = np.random.default_rng([seed, 72]).uniform(
            0, STIMULUS_PERIOD_MS, stimulus_phases.shape,
        )
    contrast = stimulus_contrast if stimulus_timing in ("shared", "private") else 0.0
    roles = np.empty((0, n_exc), dtype=np.int8)
    routes = np.empty((0, 4), dtype=np.int32)
    if bridge_order != "none":
        from bridge_stimulus import select_bridges

        roles, routes = select_bridges(mask[:n_exc, :n_exc], groups, seed)

    for arm in arms:
        drive = 8.0 if arm == "stimulus" else 0.0
        path = output_dir / f"seed{seed}_{arm}.npz"
        if path.exists():
            raise FileExistsError(path)
        start = time.perf_counter()
        print(f"seed {seed}, {arm}: starting {repeats * 80:g} s training window", flush=True)
        outputs = simulate(
            initial.copy(), destinations, sources, outgoing, incoming_edges,
            incoming, ee_targets, groups, initial_voltage,
            np.random.default_rng(np.random.SeedSequence([seed, 1])),
            np.random.default_rng(np.random.SeedSequence([seed, 2])),
            repeats, drive, noise_amplitude,
            np.random.default_rng(np.random.SeedSequence([seed, 3])),
            members, windows, tau_exc, slow_fraction, slow_decay_ms, contrast, stimulus_phases,
            ee_plasticity_bias, roles, 1 if bridge_order == "forward" else -1,
            np.random.default_rng([seed, 89]), main_stimulus_ms, ee_window_delay_steps, record_spikes,
        )
        (checkpoints, final, spikes, mark_count, high_count, window_events, train_counts,
         stimulus_counts, spike_steps, spike_cells) = outputs
        assert np.isfinite(final).all() and (final > 0).all()
        assert np.isfinite(checkpoints).all() and (checkpoints > 0).all()
        rates = spikes / np.array([1, repeats * 80, 2])[:, None] / np.array([n_exc, n_inh])
        trace = dict(spike_step=spike_steps, spike_neuron=spike_cells, spike_dt_ms=DT_MS) if record_spikes else {}
        temporary = path.with_suffix(".partial")
        with temporary.open("xb") as stream:
            np.savez_compressed(
                stream, n_exc=n_exc, seed=seed, arm=arm, groups=groups,
                src=ee_src, dst=ee_dst, pre=initial[ee], after_round=checkpoints[:, ee],
                after_rest=final[ee], rates_hz=rates, repeats=repeats, scale=4000/n_exc,
                noise_amplitude=noise_amplitude, mark_count=mark_count, high_count=high_count,
                sharing=sharing, members=members, windows=windows, window_events=window_events,
                tau_exc_ms=tau_exc, tau_sd_ms=tau_sd, train_spikes_exc=train_counts,
                slow_fraction=slow_fraction, slow_decay_ms=slow_decay_ms,
                stimulus_timing=stimulus_timing, stimulus_contrast=contrast,
                stimulus_counts=stimulus_counts,
                ee_plasticity_bias=ee_plasticity_bias, ee_window_delay_ms=ee_window_delay_ms,
                bridge_order=bridge_order,
                bridge_roles=roles, bridge_routes=routes, main_stimulus_ms=main_stimulus_ms,
                **trace,
            )
        temporary.replace(path)
        print(f"seed {seed}, {arm}: {time.perf_counter()-start:.1f} s wall time, E/I rates {rates.round(2).tolist()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-exc", type=int, default=800)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--arms", nargs="+", choices=("stimulus", "sham"),
                        default=("stimulus", "sham"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noise-amplitude", type=float, default=0.0)
    parser.add_argument("--sharing", choices=("independent","local","bridge","private"), default="independent")
    parser.add_argument("--tau-sd", type=float, default=0.0,
                        help="Across-cell SD of fixed excitatory membrane time constants (ms).")
    parser.add_argument("--slow-fraction", type=float, default=0.0,
                        help="Fraction of recurrent E→E conductance area in the slow component.")
    parser.add_argument("--slow-decay-ms", type=float, default=DEFAULT_SLOW_DECAY_MS,
                        help="Decay time (ms) of the slow recurrent E→E conductance.")
    parser.add_argument("--stimulus-timing", choices=("legacy", "uniform", "shared", "private"),
                        default="legacy", help="Timing of the additional stimulus pulses.")
    parser.add_argument("--stimulus-contrast", type=float, default=0.5,
                        help="Relative rate deviation in alternating 20 ms stimulus windows.")
    parser.add_argument("--ee-plasticity-bias", type=float, default=0.0,
                        help="Shift E-to-E plasticity from gaps into the stimulus window.")
    parser.add_argument("--bridge-order", choices=("none", "forward", "reverse"), default="none",
                        help="Add matched bridge bursts in the final 200 ms of each stimulus.")
    parser.add_argument("--main-stimulus-ms", type=int,
                        help="Deliver the same ordinary stimulus pulses within this many milliseconds.")
    parser.add_argument("--ee-window-delay-ms", type=int, default=0,
                        help="Move the one-second E-to-E learning window later in each stimulus slot.")
    parser.add_argument("--record-spikes", action="store_true",
                        help="Save spike step and neuron index for each event, relative to training onset.")
    args = parser.parse_args()
    if not 0 <= args.noise_amplitude <= 1:
        parser.error("noise amplitude must be between 0 and 1")
    if not np.isfinite(args.tau_sd) or args.tau_sd < 0:
        parser.error("tau-sd must be finite and nonnegative")
    if not 0 <= args.slow_fraction <= 1:
        parser.error("slow-fraction must be between 0 and 1")
    if not np.isfinite(args.slow_decay_ms) or args.slow_decay_ms <= EXC_DECAY_MS:
        parser.error(f"slow-decay-ms must be finite and greater than {EXC_DECAY_MS:g}")
    if not 0 <= args.stimulus_contrast < 1:
        parser.error("stimulus-contrast must be between 0 (inclusive) and 1 (exclusive)")
    if not 0 <= args.ee_plasticity_bias <= 1:
        parser.error("ee-plasticity-bias must be between 0 and 1")
    if not 0 <= args.ee_window_delay_ms <= (SLOT_STEPS - PULSE_STEPS) * DT_MS:
        parser.error("the E-to-E learning window must fit within its stimulus slot")
    max_ms = 1000 if args.bridge_order == "none" else 800
    if args.main_stimulus_ms is not None and not 0 < args.main_stimulus_ms <= max_ms:
        parser.error(f"main-stimulus-ms must be between 1 and {max_ms}")
    if args.stimulus_timing == "legacy" and (args.bridge_order != "none" or args.main_stimulus_ms not in (None, 1000)):
        parser.error("bridge or compressed stimulation requires scheduled stimulus timing")
    if args.n_exc < 40 or args.n_exc % 4 or args.repeats < 1:
        parser.error("n-exc must be >=40 and a multiple of four, and repeats must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        run_seed(args.n_exc, args.repeats, seed, args.out, args.arms, args.noise_amplitude,
                 args.sharing, args.tau_sd, args.slow_fraction, args.slow_decay_ms,
                 args.stimulus_timing, args.stimulus_contrast, args.ee_plasticity_bias,
                 args.bridge_order, args.main_stimulus_ms, args.ee_window_delay_ms, args.record_spikes)


if __name__ == "__main__":
    main()
