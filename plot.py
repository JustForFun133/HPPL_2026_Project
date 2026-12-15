import numpy as np
import matplotlib.pyplot as plt
from data import generate_synthetic_data
from impl_cython import migrate_cython_openmp


def plot_overall_speedup():
    methods = [
        "Pure Python (3 loops)",
        "NumPy (2D reference)",
        "Multiprocessing (Pool, n=8)",
        "Multiprocessing (SHM, n=8)",
        "Numba (@njit serial)",
        "Cython (serial)",
        "Numba (cache-friendly)",
        "Numba (prange parallel)",
        "MPI + Numba (n=8)",
        "Cython (OpenMP guided)",
    ]
    times = [48.6200, 3.0099, 1.6990, 1.6610, 0.3647, 0.3173, 0.1146, 0.1086, 0.1060, 0.0647]
    speedups = [times[0] / t for t in times]
    colors = [
        "#343a40",
        "#6c757d",
        "#adb5bd",
        "#adb5bd",
        "#4c78a8",
        "#f58518",
        "#72b7b2",
        "#4c78a8",
        "#54a24b",
        "#e45756",
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y = np.arange(len(methods))
    bars = ax.barh(y, times, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Execution Time (s, log scale)", fontsize=11)
    ax.set_title("2D Kirchhoff Migration Benchmark (Grid 600x600, Aperture 150)", fontsize=12, fontweight="bold")
    ax.set_xlim(0.03, 320.0)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, t, sp in zip(bars, times, speedups):
        ax.text(
            t * 1.15,
            bar.get_y() + bar.get_height() / 2,
            f"{t:.4f} s ({sp:.1f}x)",
            va="center",
            fontsize=9.2,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig("plot_1_overall_speedup.png", dpi=200)
    plt.close()


def plot_strong_scaling():
    procs = np.array([1, 2, 4, 8])

    mpi_block_t = np.array([0.3608, 0.1963, 0.1413, 0.1060])
    mpi_bal_t = np.array([0.3673, 0.1881, 0.1443, 0.1140])
    mp_shm_t = np.array([3.640, 2.340, 1.660, 1.661])

    mpi_block_sp = mpi_block_t[0] / mpi_block_t
    mpi_bal_sp = mpi_bal_t[0] / mpi_bal_t
    mp_shm_sp = 3.0493 / mp_shm_t

    comm_block_pct = [0.1, 1.0, 26.0, 35.4]
    comm_bal_pct = [0.2, 0.8, 1.1, 2.7]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(procs, procs, "k--", label="Ideal linear scaling", alpha=0.6)
    ax1.plot(procs, mpi_block_sp, "o-", linewidth=2, color="#4c78a8", label="MPI + Numba (Block)")
    ax1.plot(procs, mpi_bal_sp, "s-", linewidth=2, color="#54a24b", label="MPI + Numba (Cyclic)")
    ax1.plot(procs, mp_shm_sp, "^-", linewidth=2, color="#e45756", label="Multiprocessing + NumPy (SHM)")
    ax1.set_xticks(procs)
    ax1.set_xlabel("Number of Processes", fontsize=11)
    ax1.set_ylabel("Speedup", fontsize=11)
    ax1.set_title("Strong Scaling (Grid 600x600)", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    x = np.arange(len(procs))
    w = 0.35
    b1 = ax2.bar(x - w / 2, comm_block_pct, w, color="#e45756", edgecolor="black", linewidth=0.6, label="Block MPI (Comm + Barrier Wait)")
    b2 = ax2.bar(x + w / 2, comm_bal_pct, w, color="#54a24b", edgecolor="black", linewidth=0.6, label="Cyclic MPI (Pure Comm)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(p) for p in procs])
    ax2.set_xlabel("Number of MPI Processes", fontsize=11)
    ax2.set_ylabel("Share of Total Time (%)", fontsize=11)
    ax2.set_title("Load Imbalance vs True MPI Communication", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 42)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=9)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("plot_2_strong_scaling.png", dpi=200)
    plt.close()


def plot_pitfalls():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    labels = ["Numba Serial", "Numba Parallel", "Numba Fastmath"]
    bad_warm = [0.2959, 0.8236, 0.8579]
    good_warm = [0.0714, 0.0185, 0.0222]
    x = np.arange(len(labels))
    w = 0.35

    b1 = ax1.bar(x - w / 2, bad_warm, w, color="#e45756", edgecolor="black", linewidth=0.6, label="Slice warmup (A-layout recompile)")
    b2 = ax1.bar(x + w / 2, good_warm, w, color="#4c78a8", edgecolor="black", linewidth=0.6, label="Copy warmup (C-layout)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Execution Time (s)", fontsize=11)
    ax1.set_title("Numba JIT Memory Layout Pitfall (Grid 300x400)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, 1.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}s", ha="center", fontsize=8.5)

    modes = ["NumPy 2D\n(loop over x)", "NumPy 3D\n(full broadcast)"]
    x2 = np.arange(len(modes))
    t_vals = [1.7436, 0.9845]
    ram_vals = [2.4, 249.7]

    ax2_ram = ax2.twinx()
    bt = ax2.bar(x2 - 0.18, t_vals, 0.34, color="#4c78a8", edgecolor="black", linewidth=0.6, label="Time (s)")
    br = ax2_ram.bar(x2 + 0.18, ram_vals, 0.34, color="#f58518", edgecolor="black", linewidth=0.6, label="Peak RAM Delta (MB)")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(modes, fontsize=10)
    ax2.set_ylabel("Execution Time (s)", fontsize=11, color="#4c78a8")
    ax2_ram.set_ylabel("Peak RAM Delta (MB)", fontsize=11, color="#f58518")
    ax2.set_ylim(0, 2.2)
    ax2_ram.set_ylim(0, 300)
    ax2.set_title("NumPy Vectorization Trade-off (Grid 160x160)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in bt:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f} s", ha="center", fontsize=9, color="#4c78a8", fontweight="bold")
    for bar in br:
        h = bar.get_height()
        ax2_ram.text(bar.get_x() + bar.get_width() / 2, h + 6, f"+{h:.1f} MB", ha="center", fontsize=9, color="#d95f02", fontweight="bold")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_ram.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("plot_3_pitfalls.png", dpi=200)
    plt.close()


def plot_migration_visual():
    seis, v, params = generate_synthetic_data(n_traces=120, n_samples=150)
    img = migrate_cython_openmp(seis, v, params["dx"], params["dt"], 50)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    axes[0].imshow(seis.T, aspect="auto", cmap="seismic")
    axes[0].set_title("Input Zero-Offset Seismogram")
    axes[0].set_xlabel("Trace Index (x)")
    axes[0].set_ylabel("Time Sample (t)")

    axes[1].imshow(img.T, aspect="auto", cmap="seismic")
    axes[1].set_title("Migrated Image")
    axes[1].set_xlabel("Trace Index (x)")

    plt.tight_layout()
    plt.savefig("plot_4_migration_visual.png", dpi=200)
    plt.close()
if __name__ == "__main__":
    plot_overall_speedup()
    plot_strong_scaling()
    plot_pitfalls()
    plot_migration_visual()
    print("Saved all 4 plots successfully.")