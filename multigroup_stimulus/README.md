# Multigroup stimulation in the Litwin-Kumar & Doiron (2014) network

Code developed with assistance from Claude (Anthropic).

Train the spiking network from scratch with single-assembly stimuli (as in the paper) or with stimuli that drive
several assemblies at once, then compare weights, spontaneous activity and network metrics.

> A. Litwin-Kumar & B. Doiron. Formation and maintenance of neuronal assemblies through synaptic plasticity.
> *Nature Communications* 5:5319 (2014).

The simulator is a C/MATLAB port of the authors' `sim.jl` (Copyright (C) 2014 Ashok Litwin-Kumar), modified, and
distributed under the same licence, GNU GPL v3 or later (`LICENSE`). The multigroup protocols and analyses are additions
and are not part of the paper.

## Requirements
* MATLAB (developed with R2024a) and a C compiler: macOS or Linux. Training needs MATLAB; Python alone cannot train.
  Tested on Apple silicon macOS only.
* Python 3 for the network metrics: `pip install -r requirements.txt`

## Quick start (from a fresh clone)
In MATLAB, from the `matlab/` folder:

    train_all                % builds the simulator, then trains single, multigroup and matched networks
    plot_all                 % weight and activity figures

In a terminal, from the `python/` folder:

    python3 compute_nx_metrics.py      # network metrics, a few minutes
    python3 plot_all.py

then `plot_all` in MATLAB again to add the metrics figure.

On an 8-core Apple laptop, expect roughly 15 to 30 minutes for each 1600 s run and less for the matched run; this
depends on what else the machine is doing. For a trial run of about 10 minutes:

    S = mg_settings('experiment', 'quick', 'nrep', 1, 'matched_nrep', 1);
    train_all(S); plot_all(S)
    % terminal: python3 compute_nx_metrics.py --experiment quick --betweenness-samples 200

A trial run only checks that everything works. Its assemblies are barely trained.

## Changing parameters
All usual settings are in `matlab/mg_settings.m`; every model constant is in `simulator/lkd_params.m` and can be
overridden through `params`. Use a new experiment name for each change:

    S = mg_settings('experiment', 'strong_stim', 'rate', 12);
    S = mg_settings('experiment', 'fast_ltp', 'params', {'altp', 0.002});
    S = mg_settings('experiment', 'triples', 'combo_sizes', 3);
    S = mg_settings('experiment', 'chain', 'combos', [(1:20)' [2:20 1]'], 'run_matched', false);
    train_all(S); plot_all(S)

| what | setting |
|---|---|
| stimulus strength, duration, gap, repeats | `rate`, `dur`, `gap`, `nrep` |
| which assemblies are stimulated together | `combo_sizes` or `combos` |
| random network and assemblies | `seed` |
| plasticity, weight limits, connection probability, network size | `params` |

Limits: at most 20 assemblies; the matched design requires exactly 20 and ignores `combo_sizes`/`combos`
(its exposure matching assumes the default 2-3 design). If you change weight limits, adjust `weight_clim`.
Large parameter changes can make the network silent or runaway: check the rates printed in each run's `train.log`.
`train_all` refuses to reuse a run that was made with other settings.

## Figures
| output | MATLAB / Python code |
|---|---|
| `fig_multigroup_weights.png` | `plot_fig_multigroup_weights` |
| `fig_assembly_formation_multi.png` | `plot_fig_assembly_formation` |
| `fig_assembly_formation_authors.png` (optional) | `plot_fig_assembly_formation`, `simulate_authors` |
| `fig_multigroup_nx_excitatory.png` | `plot_fig_nx_excitatory`, `compute_nx_metrics.py` |

Figures go to `figures/<experiment>/{matlab,python}/`, results to `results/<experiment>/`.

## Optional: the authors' trained network
Not included here. Obtain `trained.h5` from the authors' code distribution and put it in the repository folder (it is
ignored by git), or point to it before starting MATLAB or Python:

    export LKD_TRAINED_H5=/path/to/trained.h5

(or in MATLAB `setenv('LKD_TRAINED_H5', '/path/to/trained.h5')`), and run `simulate_authors` once. The file holds only
final weights and assembly membership, so in its figure panel b shows final values, the spikes are simulated by this
code, and the "before" network is rebuilt on its connections with initial weight values.

## Tests
    % MATLAB, from the repository root
    addpath simulator matlab; build_mex; runtests('tests')
    # terminal
    python3 tests/test_python.py

## Differences from sim.jl
* Each neuron has its own random stream, so a Julia run is not reproduced spike by spike.
* The fast build uses precomputed reciprocals and applies potentiation after the serial updates within a time step.
  `lkd_core_strict` keeps the literal arithmetic and is checked against a line-by-line MATLAB translation.
* `P.quirk_julia = 1` (default) keeps a feature of sim.jl: it tests `cc < Ne`, so neuron `Ne` is treated as inhibitory
  in several places and its outgoing weights saturate. That neuron is excluded from the weight and network analyses.
* Initial E->E weight is 2.86 pF as in sim.jl (the paper's table lists 2.76), and plasticity starts after 10 s.

## Notes for interpreting the figures
* One training run (one seed) per condition. Repeat with other seeds before drawing conclusions.
* With 20 combinations of 2-3 assemblies, each assembly is stimulated about 2.5 times as often as in the single
  protocol; the matched run controls for this. A random draw can leave an assembly never stimulated.
* Weight figure, panels b and c: the diagonal is not computed and is drawn in the lowest colour.
* Assembly-formation panel c draws connections above half the maximum weight; the network metrics instead use the
  strongest 2% of E->E weights. Both rules are analysis choices, not from the paper.
* Average path length is computed on the largest strongly connected component.
