import time
import numpy as np
from memory_profiler import memory_usage
from data import generate_synthetic_data
from baseline import migrate_numpy

def migrate_numpy_3d_naive(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """Full 3D-vectorized with no python cycles"""
    n_traces, n_samples = seis.shape
    ix = np.arange(n_traces)[:, None, None]      
    ixs = np.arange(n_traces)[None, :, None]     
    dist_sq = ((ix - ixs) * dx) ** 2             
    ap_mask = np.abs(ix - ixs) <= aperture       
    t0_sq = (np.arange(n_samples, dtype=np.float64) * dt) ** 2
    inv_v_sq = 4.0 / (v**2)
    t = np.sqrt(t0_sq[None, None, :] + dist_sq * inv_v_sq[None, None, :])
    ft = t / dt
    it = ft.astype(np.int64)
    mask = ap_mask & (it < (n_samples - 1))
    it_safe = np.where(mask, it, 0)
    frac = ft - it_safe
    vals = seis[ixs, it_safe] * (1.0 - frac) + seis[ixs, it_safe + 1] * frac
    return np.sum(np.where(mask, vals, 0.0), axis=1)

def measure_mem_and_time(fn, args):
    base_mem = memory_usage(-1, interval=0.01, timeout=0.05)[0]
    t0 = time.perf_counter()
    peak_mem, res = memory_usage(
        (fn, args), interval=0.01, max_usage=True, retval=True
    )
    elapsed = time.perf_counter() - t0
    return elapsed, max(0.0, peak_mem - base_mem), res

if __name__ == "__main__":
    seis, v, params = generate_synthetic_data(n_traces=160, n_samples=160)
    dx, dt = params["dx"], params["dt"]
    aperture = 50

    t_2d, mem_2d, img_2d = measure_mem_and_time(
        migrate_numpy, (seis, v, dx, dt, aperture)
    )
    t_3d, mem_3d, img_3d = measure_mem_and_time(
        migrate_numpy_3d_naive, (seis, v, dx, dt, aperture)
    )

    diff = np.max(np.abs(img_2d - img_3d))
    print("Grid: 160x160, aperture: 50")
    print(f"NumPy 2D (loop over ix time = {t_2d:.4f}s  peak RAM delta = +{mem_2d:.1f} MB")
    print(f"NumPy 3D (no loops) time = {t_3d:.4f}s peak RAM delta = +{mem_3d:.1f} MB")
    print(f"Memory ratio (3D / 2D) {mem_3d / max(mem_2d, 0.1):.1f}x | Max diff: {diff:.2e}")
    print(
        f"Extrapolated 1 array for 600x600: "
        f"{(600 * 600 * 600 * 8) / (1024**3):.2f} GB"
    )