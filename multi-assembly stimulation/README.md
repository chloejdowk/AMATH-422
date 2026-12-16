# Multi-assembly stimulation

All code used to reproduce the figures of Section 4.3 (Figures 16-18).

## Requirements
* MATLAB (developed with R2024a) and a C compiler, on macOS or Linux. Tested on Apple silicon macOS only.
* Python 3: `pip install -r requirements.txt`

## Run
1. In MATLAB, from this folder: `train_all`
   (three training runs; more than an hour in total on an Apple silicon laptop)
2. In a terminal, from this folder:

       python3 pair_weights.py
       python3 coreactivation.py
       python3 network_metrics.py
       python3 make_figures.py

Figures are written to `figures/`. The scripts also print the numbers quoted in the text.

To check that the code runs without the full training, use `train_all(1, 1, 'results_test')` in MATLAB and set
`RESULTS_DIR=results_test` for the Python scripts. The networks from this short run are barely trained.

## Files
| file | purpose | figure |
|---|---|---|
| `train_all.m` | trains the single, multi and matched networks | all |
| `simulator/` | spiking network and plasticity (C and MATLAB) | all |
| `load_runs.py` | reads the training output | all |
| `pair_weights.py` | weights between assemblies | 17 |
| `coreactivation.py` | correlation of spontaneous rates between assemblies | 17 |
| `network_metrics.py` | clustering, path length, small-world index | 18 |
| `make_figures.py` | draws the figures | 16-18 |

## Source and licence
The simulator is a C/MATLAB port of `sim.jl` by Litwin-Kumar and Doiron, *Nature Communications* 5:5319 (2014),
Copyright (C) 2014 Ashok Litwin-Kumar, modified. It is distributed under the GNU GPL v3 or later (`LICENSE`).
The multi-assembly protocols and analyses are additions and are not part of the paper.
