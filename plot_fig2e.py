import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Parameters
T = 4.0
bin_width = 0.02
stim_onset = 3.0
target_assembly = 20

bins = np.linspace(
    0, T, int(T / bin_width) + 1
)

time = (bins[:-1] + bins[1:]) / 2

# 2. Load spike data
before = pd.read_csv("spikes_before_v2.csv")
after = pd.read_csv("spikes_after_v2.csv")

membership = pd.read_csv(
    "assembly_membership_fig2d_v2.csv"
).drop_duplicates()

assemblies = sorted(
    membership["assembly_id"].unique()
)

# 3. Calculate assembly firing rates
def calculate_rates(spikes):

    rates = []

    for assembly in assemblies:

        neurons = membership.loc[
            membership["assembly_id"] == assembly,
            "neuron_id"
        ].unique()

        spike_times = spikes.loc[
            spikes["neuron_id"].isin(neurons),
            "time_ms"
        ].to_numpy() / 1000

        counts, _ = np.histogram(
            spike_times,
            bins=bins
        )

        rate = counts / (
            len(neurons) * bin_width
        )

        rates.append(rate)

    return np.array(rates)

rates_before = calculate_rates(before)
rates_after = calculate_rates(after)

# 4. Smooth rates for visualization
def smooth_rates(rates):

    kernel = np.ones(3) / 3

    return np.array([
        np.convolve(
            np.pad(rate, (1, 1), mode="edge"),
            kernel,
            mode="valid"
        )
        for rate in rates
    ])

smooth_before = smooth_rates(rates_before)
smooth_after = smooth_rates(rates_after)

# 5. Shared vertical scale
ymax = max(
    50,
    smooth_before.max(),
    smooth_after.max()
) * 1.10

# 6. Plot
fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 2.6),
    sharey=True
)

def draw_rates(ax, rates, title):

    for rate in rates:

        ax.plot(
            time,
            rate,
            color="#777777",
            linewidth=1.1
        )

    ax.set_xlim(0, T)
    ax.set_ylim(0, ymax)

    ax.set_title(title, fontsize=12)

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

draw_rates(
    axes[0],
    smooth_before,
    "Before (reconstructed)"
)

draw_rates(
    axes[1],
    smooth_after,
    "After training"
)

axes[0].set_ylabel(
    "Rate",
    fontsize=13,
    labelpad=12
)

# 7. Horizontal scale bar: 1 second
axes[0].plot(
    [0, 1],
    [-0.08 * ymax, -0.08 * ymax],
    color="black",
    linewidth=2,
    clip_on=False
)

axes[0].text(
    0.5,
    -0.13 * ymax,
    "1 s",
    ha="center",
    va="top",
    fontsize=12
)

# 8. Vertical scale bar: 50 Hz
axes[1].plot(
    [-0.08, -0.08],
    [0, 50],
    color="black",
    linewidth=2,
    clip_on=False
)

axes[1].text(
    -0.17,
    25,
    "50 Hz",
    rotation=90,
    ha="center",
    va="center",
    fontsize=12,
    clip_on=False
)

fig.subplots_adjust(
    left=0.07,
    right=0.98,
    bottom=0.25,
    top=0.85,
    wspace=0.17
)

# 9. Save figures
fig.savefig(
    "figure2e_reproduction.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    "figure2e_reproduction.pdf",
    bbox_inches="tight"
)

# 10. Export unsmoothed rates
def export_rates(rates, filename):

    df = pd.DataFrame(
        rates.T,
        columns=[
            f"assembly_{k}" for k in assemblies
        ]
    )

    df.insert(0, "time_s", time)
    df.to_csv(filename, index=False)

export_rates(
    rates_before,
    "assembly_rates_before.csv"
)

export_rates(
    rates_after,
    "assembly_rates_after.csv"
)

# 11. Quantitative diagnostics
spontaneous = time < stim_onset
evoked = time >= stim_onset

target_idx = assemblies.index(target_assembly)

def report(name, rates):

    print(f"\n{name}")

    print(
        "Mean spontaneous rate:",
        rates[:, spontaneous].mean()
    )

    print(
        "Peak spontaneous rate:",
        rates[:, spontaneous].max()
    )

    print(
        "Spontaneous rate SD:",
        rates[:, spontaneous].std()
    )

    print(
        "Target assembly evoked mean rate:",
        rates[target_idx, evoked].mean()
    )

    print(
        "Target assembly evoked peak rate:",
        rates[target_idx, evoked].max()
    )

print("Rate matrix shape:", rates_before.shape)

report("BEFORE", rates_before)
report("AFTER", rates_after)

print("\nFigure 2e saved successfully.")

plt.close(fig)
