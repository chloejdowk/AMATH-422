# AMATH 422 · Small-world structure in a spiking network

This project adapts the neuronal assembly model of [Litwin-Kumar and Doiron (2014)](https://doi.org/10.1038/ncomms6319) to test whether stimulus timing and excitatory plasticity can produce highly clustered networks with efficient global connectivity.

## Training

The reduced model has 800 excitatory and 200 inhibitory neurons. Each of six training rounds presents 20 overlapping groups in 4-second slots. The candidate combines two changes to the matched baseline:

1. Compress each 1,000 ms stimulus into 500 ms by halving every pulse time relative to onset. Pulse counts and amplitudes stay fixed.
2. Multiply excitatory-to-excitatory (E→E) voltage-based spike-timing-dependent plasticity (STDP) updates by 4 during the first second of each slot and by 0 during the following three seconds. Weight normalization continues throughout. The membrane-voltage equation uses the original form with a 20 ms excitatory membrane time constant.

## Results

Means over held-out seeds 425–427 for directed graphs retaining the strongest 2% of possible E→E edges. Global efficiency averages inverse directed shortest-path lengths over all ordered pairs, assigning zero to unreachable pairs. Each ratio divides the observed metric by its mean over 32 randomized graphs that preserve every node's in-degree and out-degree. Ratios are computed per seed before averaging. [Per-seed results at all five densities](small_world_experiment/results.csv)

| Input | E→E STDP window | Raw clustering | Clustering ratio | Raw global efficiency | Efficiency ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,000 ms, shared rhythm | Ungated | 0.1392 | 0.999 | 0.0865 | 0.899 |
| 1,000 ms, shared rhythm | 0–1 s | 0.1212 | 1.003 | 0.1053 | 0.507 |
| 500 ms, shared rhythm | Ungated | 0.1283 | 1.005 | 0.1260 | 0.861 |
| **500 ms, shared rhythm** | **0–1 s** | **0.1130** | **1.924** | **0.2745** | **0.915** |
| 500 ms, uniform timing | 0–1 s | 0.1136 | 1.834 | 0.2694 | 0.907 |
| 500 ms, shared rhythm | 1–2 s | 0.1398 | 1.003 | 0.0902 | 0.909 |

**Raw mean clustering across the full E→E graph fell from 0.1392 to 0.1130.** The candidate's degree-matched null averaged 0.0588, so its clustering was about **1.9 times** the corresponding random baseline. Strong-edge triangles per stimulated group rose from 6.92 to 250.30. Moving the plasticity window one second later removed most of the gains in within-group structure and raw global efficiency. Uniform timing also reached both targets at 2%.

The shared-rhythm candidate met the clustering and efficiency ratio targets (≥1.4 and ≥0.90) in 3/3 seeds at 2% and 2.5%, 2/3 at 1.5%, and 0/3 at 1% and 5%.

## Training activity

![Black-and-white spike raster from the start of training round six](small_world_experiment/spike-raster.png)

Each dot is a recorded spike from one of the 1,000 neurons during the first 2 seconds of round six for seed 425. The stimulus occupies the first 500 ms.

## Reproduce

Use Python 3.11 in a dedicated environment and run from the repository root:

```sh
python -m pip install numpy==1.24.3 numba==0.57.1 scipy==1.11.1 matplotlib==3.7.2 threadpoolctl==2.2.0
cd small_world_experiment
python run_experiment.py --run-dir run
```

The command runs all 18 simulations and writes checkpoints, logs, `results.csv`, and `spike-raster.png` under `run/`. Run a single stage with `--stage train`, `--stage analyze`, or `--stage raster`. The simulator adapts the original Julia implementation under [GPL v3 or later](COPYING).
