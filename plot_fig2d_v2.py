import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 1. Load spike data
before = pd.read_csv("spikes_before_v2.csv")
after = pd.read_csv("spikes_after_v2.csv")

membership = pd.read_csv(
    "assembly_membership_fig2d_v2.csv"
)

# 2. Sort neurons by assembly
membership = (
    membership
    .drop_duplicates()
    .sort_values(["assembly_id", "neuron_id"])
    .reset_index(drop=True)
)

membership["raster_row"] = np.arange(
    len(membership)
)

# 3. Prepare raster data
def prepare_raster(spikes):

    raster = spikes.merge(
        membership,
        on="neuron_id",
        how="inner"
    )

    raster["time_s"] = (
        raster["time_ms"] / 1000
    )

    return raster

raster_before = prepare_raster(before)
raster_after = prepare_raster(after)

# 4. Plot settings
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.linewidth": 1.2
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 5.8),
    sharey=True
)

# 5. Draw raster
def draw_raster(ax, raster, title):

    ax.scatter(
        raster["time_s"],
        raster["raster_row"],
        s=1.0,
        c="black",
        marker=".",
        linewidths=0,
        rasterized=True
    )

    ax.set_xlim(0, 4)

    ax.set_ylim(
        len(membership) - 0.5,
        -0.5
    )

    ax.set_box_aspect(1)

    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_title(
        title,
        fontsize=13,
        pad=8
    )

    # Spontaneous activity bar
    ax.add_patch(
        Rectangle(
            (0, -0.035),
            0.75,
            0.025,
            transform=ax.transAxes,
            facecolor="#555555",
            edgecolor="none",
            clip_on=False
        )
    )

    # Evoked activity bar
    ax.add_patch(
        Rectangle(
            (0.75, -0.035),
            0.25,
            0.025,
            transform=ax.transAxes,
            facecolor="#ed8b32",
            edgecolor="none",
            clip_on=False
        )
    )

    ax.text(
        0.375, -0.055,
        "Spontaneous",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        color="#555555"
    )

    ax.text(
        0.875, -0.055,
        "Evoked",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        color="#ed8b32"
    )

# 6. Draw both conditions
draw_raster(
    axes[0],
    raster_before,
    "Before (reconstructed)"
)

draw_raster(
    axes[1],
    raster_after,
    "After training"
)

axes[0].set_ylabel(
    "Neuron",
    fontsize=13,
    labelpad=10
)

fig.subplots_adjust(
    left=0.08,
    right=0.98,
    top=0.92,
    bottom=0.16,
    wspace=0.15
)

# 7. Save figures
fig.savefig(
    "figure2d_reproduction_v2.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    "figure2d_reproduction_v2.pdf",
    dpi=600,
    bbox_inches="tight"
)

# 8. Diagnostics
print("Total raster rows:", len(membership))
print("Before plotted spikes:", len(raster_before))
print("After plotted spikes:", len(raster_after))

print("\nFigure 2d V2 saved successfully.")

plt.close(fig)
