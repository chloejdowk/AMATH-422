# Reachability after neuronal assembly training

How do stimulus timing and group membership affect which neurons can reach one another through strong excitatory connections? In this supplementary experiment, **Recruit 40 reduced the unreachable rate from 19.25% to 0.50%**. Compressing the stimulus and restricting the learning window raised it to 39.67%.

[Project overview](../README.md) · [Results and pair counts](results.csv) · [Model reproduction](../assembly_reproduction/README.md)

## Training protocols

We used the same initial network (4,000 excitatory and 1,000 inhibitory neurons) and random seed (422) for all three protocols. Each protocol presented 20 stimulus groups per round for 20 rounds, with the same total number of stimulus pulses.

- **Original** — Stimulate one group for 1 s, followed by 3 s of background activity.
- **500 ms + window** — Halve pulse times relative to onset. Multiply excitatory-to-excitatory (E→E) spike-timing-dependent plasticity (STDP) updates by four during the first second of each 4 s slot and by zero for the remaining 3 s.
- **Recruit 40** — Keep the original timing. Replace 40 neurons exclusive to each group with 40 neurons outside all original groups. Rotate both sets each round.

## Results

We retained the strongest 319,920 directed E→E connections, equal to 2% of all possible ordered pairs of distinct excitatory neurons. The **unreachable rate** is the percentage of all 15,996,000 ordered pairs with no directed path in the retained graph. Mean path length counts hops over reachable pairs only.

| Condition | Unreachable rate | Mean path length (hops) | Clustering |
| --- | ---: | ---: | ---: |
| Untrained | 0.00% | 2.178 | 0.0200 |
| Original | 19.25% | 2.729 | 0.1312 |
| 500 ms + window | 39.67% | 2.586 | 0.1398 |
| Recruit 40 | **0.50%** | 2.751 | 0.1245 |

## Why the mean path length rose with recruitment

Recruit 40 preserved all 12,916,784 pairs reachable under original training. For those same pairs, the mean path shortened from 2.729 to 2.648 hops. The **2,999,236 additional reachable pairs** averaged 3.195 hops, raising the overall mean slightly. This single-seed result shows a gain in reachability under the selected threshold. It does not establish a general improvement in small-world properties.

## Matched conditions

[train.py](train.py) reads the original wiring and group membership, then resets existing E→E weights to 2.76 pF and inhibitory-to-excitatory weights to 48.7 pF. After a 10 s warm-up, each condition runs for 1,600 s at a 0.1 ms time step. The 20 overlapping groups contain approximately 200 excitatory neurons each.

Each presentation and member position has its own stimulus pulse stream, generated at 8 kHz over a 1 s source interval. The timing condition delivers those pulses in 500 ms. Only E→E potentiation and depression are gated. Inhibitory learning and weight normalization continue. In Recruit 40, the same streams go to the replacement neurons at the original times. The runner checks pulse counts for all 400 presentations against Original. The reference runs had 639,961,446 stimulus pulses each.

## Graph analysis

[analyze.py](analyze.py) keeps all 4,000 excitatory neurons, including isolates. It ranks existing E→E synapses by weight and breaks ties with a shared random ordering seeded by `[422, 4]`. All initial E→E weights are equal, so that ordering selects the untrained edges. The 319,920 retained edges are unweighted for path and clustering calculations.

For each source, `nx.all_pairs_shortest_path_length` returns distances to reachable targets. Excluding zero-length self-pairs gives the reachable count **r**. With **n = 4,000**, the unreachable percentage is **100 × (1 − r / [n(n − 1)])**. Each direction counts separately. The mean uses only positive finite distances. Clustering is the mean directed local clustering coefficient from `nx.average_clustering`.

The analysis also compares ordered pairs reachable under both Original and Recruit 40, pairs gained and pairs lost. These comparisons refer to the selected strong-edge graphs. The underlying synapse locations stay fixed. Results describe one seed (422) and one density (2%). Long spiking simulations may diverge across numerical environments.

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
