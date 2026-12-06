import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# 1. Load V3 network
data = np.load("fig2c_subnetwork_v3.npz")

W_before = data["W_before"]
W_after = data["W_after"]
M = data["membership"]

N = len(M)
threshold = 11.59

rng = np.random.default_rng(42)

# 2. Define overlapping assembly centers
centers = np.array([
    [0.30, -0.15],
    [-0.30, -0.15],
    [0.00, 0.35]
])

# 3. Membership-based positions
membership_count = M.sum(axis=1)

base_positions = (
    M @ centers
) / membership_count[:, None]

# 4. Add spatial variability
angle = rng.uniform(0, 2*np.pi, N)
radius = 0.70 * np.sqrt(
    rng.uniform(0, 1, N)
)

noise = np.column_stack([
    radius * np.cos(angle),
    radius * np.sin(angle)
])

positions = base_positions + noise

# Center and normalize layout
positions -= positions.mean(axis=0)

positions /= np.max(
    np.linalg.norm(positions, axis=1)
)

# 5. Color all Assembly 1 members
node_colors = np.where(
    M[:, 0] == 1,
    "#E68613",
    "#222222"
)

# 6. Network drawing function
def draw_network(ax, W, title):

    weak = (W > 0) & (W <= threshold)
    strong = W > threshold

    # Weak connections
    i, j = np.where(weak)

    segments = np.stack(
        [positions[i], positions[j]],
        axis=1
    )

    ax.add_collection(LineCollection(
        segments,
        colors="#666666",
        linewidths=0.35,
        alpha=0.18,
        zorder=1
    ))

    # Strong connections
    i, j = np.where(strong)

    segments = np.stack(
        [positions[i], positions[j]],
        axis=1
    )

    ax.add_collection(LineCollection(
        segments,
        colors="#E68613",
        linewidths=0.35,
        alpha=0.30,
        zorder=2
    ))

    # Draw neurons
    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        c=node_colors,
        marker="^",
        s=12,
        linewidths=0,
        zorder=3
    )

    ax.set_title(title, fontsize=14)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")

# 7. Draw before and after
fig, axes = plt.subplots(
    1, 2, figsize=(8, 4.2)
)

draw_network(
    axes[0],
    W_before,
    "Before (reconstructed)"
)

draw_network(
    axes[1],
    W_after,
    "After"
)

# 8. Legend
fig.text(
    0.91, 0.88,
    "Strong",
    color="#E68613",
    fontsize=12
)

fig.text(
    0.91, 0.83,
    "Weak",
    color="#666666",
    fontsize=12
)

fig.subplots_adjust(
    left=0.02,
    right=0.89,
    bottom=0.03,
    top=0.92,
    wspace=0.08
)

# 9. Save final figures
fig.savefig(
    "figure2c_reproduction_v3.png",
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    "figure2c_reproduction_v3.pdf",
    bbox_inches="tight"
)

np.save(
    "fig2c_node_positions_v3.npy",
    positions
)

# 10. Verify results
print("Figure 2c V3 saved successfully.")
print("Total neurons:", N)
print("Orange neurons:", M[:, 0].sum())
print("Overlapping neurons:",
      np.sum(membership_count > 1))
print("Before strong edges:",
      np.sum(W_before > threshold))
print("After strong edges:",
      np.sum(W_after > threshold))
