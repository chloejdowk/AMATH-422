# Neuronal assembly reproduction in Python

This package adapts the 5,000-neuron model from Litwin-Kumar and Doiron (2014). It uses 4,000 excitatory and 1,000 inhibitory neurons and a 0.1 ms integration step. The Figure 2 snapshot experiment reads the authors' trained weights and assembly membership from the repository's [trained.h5](../trained.h5). [Paper](https://doi.org/10.1038/ncomms6319)

## Reproduced figures

- Figure 2c–e shows the connection weights, spike rasters and assembly firing rates from the full Julia training run. [Figure 2c–e](figures/fig2c-e-julia-full-training.png)
- Figure 6b shows spontaneous activity before retraining, with the same spikes grouped by old and new assembly membership. [Figure 6b](figures/fig6b-before-retraining.png)
- Figure 6c shows spontaneous activity after retraining, with brief reactivations concentrated in the new assemblies. [Figure 6c](figures/fig6c-after-retraining.png)

## Run Figure 2c–e

Use Python 3.11 in a dedicated environment. From the repository root, run the following commands.

```sh
cd assembly_reproduction
python -m pip install -r requirements.txt
python simulate.py fig2-snapshot runs/fig2-snapshot
python figures.py fig2 runs/fig2-snapshot --raster-dot-area 0.45
```

The simulator writes spike records, neuron counts and a run log. The plotting command writes `figure_2cde.png` and `figure_2cde_metrics.json` into the same run directory. The 0.45 pt² marker area matches the denser Figure 2d rendering. The snapshot experiment uses simulation seed 422, three seconds of spontaneous activity and a one-second probe of assembly 20 on each side.

To initialize the plastic weights and run the full 1,600-second training protocol, use a fresh output directory.

```sh
python simulate.py fig2-training runs/fig2-training
python figures.py fig2 runs/fig2-training --raster-dot-area 0.45
```

## Figure 1c control

```sh
python simulate.py fig1 runs/fig1
python figures.py fig1 runs/fig1
python diagnostics.py fig1 runs/fig1 runs/fig1/members.bin
```

This control uses seed 422, initial excitatory-to-excitatory weights of 2.76 pF and 200 seconds of training without inhibitory STDP or excitatory input normalization. The Julia control runs showed sustained activity in a single assembly. The paper shows repeated whole-network synchronization after training.

## Figure 6b and 6c plotting

The remapping experiment was run with the Julia simulator. To render and compare its completed run directories, use the Python commands below. The plotting and diagnostics read the saved group membership, spontaneous spikes and retrained weight matrix.

```sh
python figures.py fig6b path/to/fig6-before-run
python figures.py fig6c path/to/fig6-full-run
python figures.py fig6b path/to/fig6-full-run
python diagnostics.py fig6 path/to/fig6-before-run path/to/fig6-full-run
```

The model adaptation is distributed under the [GNU GPL v3 or later](../COPYING). The Julia random-number implementation and lookup tables retain their [MIT license notice](JULIA_RANDOM_LICENSE.txt).
