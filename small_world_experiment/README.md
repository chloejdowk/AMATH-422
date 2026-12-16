# Reachability after neuronal assembly training

This supplementary experiment compares the [three training protocols](../README.md#training-protocols) at a fixed directed graph density. The [published results](results.csv) include an untrained reference. No training is needed to read the table.

## Reproduce from the repository root

Use a dedicated Python 3.11 environment. The scripts read [trained.h5](../trained.h5) and use the [shared simulator](../assembly_reproduction/simulate.py) and its random sampling tables. The simulator adapts the authors' Julia code under [GPL v3 or later](../COPYING).

```sh
python -m pip install -r small_world_experiment/requirements.txt
python small_world_experiment/run_experiment.py --run-dir run
```

Choose a fresh run directory. Full training runs sequentially and can take several hours. Allow at least 1 GB of disk space for the three sets of weights and diagnostics. The runner writes `run/results.csv` and prints the pair comparison for Original and Recruit 40. It leaves the checked-in CSV unchanged.

To split training and analysis, use the following two commands with the same directory. If the weights already exist, run only the second command.

```sh
python small_world_experiment/run_experiment.py --run-dir run --stage train
python small_world_experiment/run_experiment.py --run-dir run --stage analyze
```

## Matched conditions

[train.py](train.py) reads the original wiring and group membership, then resets existing E→E weights to 2.76 pF and inhibitory-to-excitatory weights to 48.7 pF. After a 10 s warm-up, each condition runs for 1,600 s at a 0.1 ms time step. The 20 overlapping groups contain approximately 200 excitatory neurons each.

Each presentation and member position has its own stimulus pulse stream, generated at 8 kHz over a 1 s source interval. The timing condition delivers those pulses in 500 ms. Only E→E potentiation and depression are gated. Inhibitory learning and weight normalization continue. In Recruit 40, the same streams go to the replacement neurons at the original times. The runner checks pulse counts for all 400 presentations against Original. The reference runs had 639,961,446 stimulus pulses each.

## Graph analysis

[analyze.py](analyze.py) keeps all 4,000 excitatory neurons, including isolates. It ranks existing E→E synapses by weight and breaks ties with a shared random ordering seeded by `[422, 4]`. All initial E→E weights are equal, so that ordering selects the untrained edges. The 319,920 retained edges are unweighted for path and clustering calculations.

For each source, `nx.all_pairs_shortest_path_length` returns distances to reachable targets. Excluding zero-length self-pairs gives the reachable count **r**. With **n = 4,000**, the unreachable percentage is **100 × (1 − r / [n(n − 1)])**. Each direction counts separately. The mean uses only positive finite distances. Clustering is the mean directed local clustering coefficient from `nx.average_clustering`.

The analysis also compares ordered pairs reachable under both Original and Recruit 40, pairs gained and pairs lost. These comparisons refer to the selected strong-edge graphs. The underlying synapse locations stay fixed. Results describe one seed (422) and one density (2%). Long spiking simulations may diverge across numerical environments.
