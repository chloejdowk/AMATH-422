# AMATH 422 · Small-world structure in a spiking network

This project studies how learning shapes neuronal assemblies in the spiking network of [Litwin-Kumar and Doiron (2014)](https://doi.org/10.1038/ncomms6319).

## Supplementary experiment · Unreachable rate

Can more neurons reach one another through strong excitatory connections if we change which neurons receive the stimulus? In a single matched comparison, **Recruit 40 reduced the unreachable rate from 19.25% to 0.50%**. Compressing the stimulus and restricting the learning window raised it to 39.67%.

### Training protocols

All trained conditions used the same initial network, 4,000 excitatory and 1,000 inhibitory neurons, seed 422, and 20 rounds of 20 stimulus groups. We kept the stimulus pulse count fixed.

- **Original** — Stimulate one group for 1 s, followed by 3 s of background activity.
- **500 ms + window** — Halve pulse times relative to onset. Multiply excitatory-to-excitatory (E→E) STDP updates by four during the first second of each 4 s slot and by zero for the remaining 3 s.
- **Recruit 40** — Keep the original timing. Replace 40 neurons exclusive to each group with 40 neurons outside all original groups. Rotate both sets each round.

### Results

We retained the strongest 319,920 directed E→E connections, equal to 2% of all possible ordered pairs of distinct excitatory neurons. The **unreachable rate** is the percentage of these 15,996,000 pairs with no directed path in the retained graph. Mean path length counts hops over reachable pairs only.

| Condition | Unreachable rate | Mean path length (hops) | Clustering |
| --- | ---: | ---: | ---: |
| Untrained | 0.00% | 2.178 | 0.0200 |
| Original | 19.25% | 2.729 | 0.1312 |
| 500 ms + window | 39.67% | 2.586 | 0.1398 |
| Recruit 40 | **0.50%** | 2.751 | 0.1245 |

### Why the mean path length rose with recruitment

Recruit 40 preserved all 12,916,784 pairs reachable under original training. For those same pairs, the mean path shortened from 2.729 to 2.648 hops. The **2,999,236 additional reachable pairs** averaged 3.195 hops, raising the overall mean slightly. This single-seed result shows a gain in reachability under the selected threshold. It does not establish a general improvement in small-world properties.

[Results and pair counts](small_world_experiment/results.csv) · [Reproduction instructions](small_world_experiment/README.md) · [Original model reproduction](assembly_reproduction/README.md)
