"""Top-down trajectory plot: estimated path (from the optimized CUDA-C
point-to-plane-graph pipeline) vs KITTI ground truth, sequence 04.

KITTI camera-frame convention: X right, Y down, Z forward -- a top-down
"bird's eye" driving-path view plots X (lateral) against Z (distance
travelled forward).

Run:  python plot_trajectory.py <ground_truth.txt> <estimated.txt> <out.png>
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Palette (validated, dataviz reference instance, light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
GT_COLOR = "#2a78d6"   # categorical slot 1 (blue)
EST_COLOR = "#1baf7a"  # categorical slot 2 (aqua)


def load_xz(path):
    rows = np.loadtxt(path)
    x = rows[:, 3]
    z = rows[:, 11]
    return x, z


def main():
    gt_path, est_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    gt_x, gt_z = load_xz(gt_path)
    est_x, est_z = load_xz(est_path)

    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    # Forward distance (z) is ~400m vs a few meters of lateral (x) drift on
    # this mostly-straight segment, so z is the wide horizontal axis here.
    ax.plot(gt_z, gt_x, color=GT_COLOR, linewidth=2.5, label="ground truth", zorder=3)
    ax.plot(est_z, est_x, color=EST_COLOR, linewidth=2, linestyle="--",
            label="CUDA-C point-to-plane (optimized)", zorder=4)
    ax.scatter([gt_z[0]], [gt_x[0]], color=INK, s=50, zorder=5, marker="o")
    ax.annotate("start", (gt_z[0], gt_x[0]), textcoords="offset points",
                xytext=(0, 12), color=INK, fontsize=10, fontweight="bold")

    ax.set_xlabel("distance travelled, z (m)", color=INK_SECONDARY)
    ax.set_ylabel("lateral drift, x (m)", color=INK_SECONDARY)
    ax.set_title("KITTI sequence 04: estimated vs ground-truth trajectory "
                 "(near-straight segment, lateral axis exaggerated)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(loc="upper left", frameon=False, labelcolor=INK_SECONDARY, fontsize=9)
    ax.margins(x=0.03, y=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
