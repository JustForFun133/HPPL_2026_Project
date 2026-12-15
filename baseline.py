import math
import time
import numpy as np
import matplotlib.pyplot as plt
from data import generate_synthetic_data

def migrate_python(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """Pure Python with 3 cycles"""
    n_traces, n_samples = seis.shape
    image = np.zeros((n_traces, n_samples), dtype=np.float64)
    for ix in range(n_traces):
        x_min = max(0, ix - aperture)
        x_max = min(n_traces, ix + aperture + 1)
        for it0 in range(n_samples):
            t0 = it0 * dt
            t0_sq = t0 * t0
            inv_v_sq = 4.0 / (v[it0] * v[it0])
            acc = 0.0
            for ixs in range(x_min, x_max):
                dist = (ix - ixs) * dx
                t = math.sqrt(t0_sq + dist * dist * inv_v_sq)
                ft = t / dt
                it = int(ft)
                if it < n_samples - 1:
                    frac = ft - it
                    acc += seis[ixs, it] * (1.0 - frac) + seis[ixs, it + 1] * frac

            image[ix, it0] = acc
    return image

def migrate_numpy(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """ Vectorized on numpy with traces and time"""
    n_traces, n_samples = seis.shape
    image = np.zeros((n_traces, n_samples), dtype=np.float64)
    t0_sq = (np.arange(n_samples, dtype=np.float64) * dt) ** 2  
    inv_v_sq = 4.0 / (v**2)                                     
    for ix in range(n_traces):
        x_min = max(0, ix - aperture)
        x_max = min(n_traces, ix + aperture + 1)
        ixs = np.arange(x_min, x_max)[:, None]                  
        dist_sq = ((ix - ixs) * dx) ** 2                        
        t = np.sqrt(t0_sq[None, :] + dist_sq * inv_v_sq[None, :])
        ft = t / dt
        it = ft.astype(np.int64)
        mask = it < (n_samples - 1)
        it_safe = np.where(mask, it, 0)
        frac = ft - it_safe
        vals = seis[ixs, it_safe] * (1.0 - frac) + seis[ixs, it_safe + 1] * frac
        image[ix, :] = np.sum(np.where(mask, vals, 0.0), axis=0)
    return image
if __name__ == "__main__":
    seis, v, params = generate_synthetic_data(n_traces=120, n_samples=150)
    dx, dt = params["dx"], params["dt"]
    aperture = 50
    t0 = time.perf_counter()
    img_py = migrate_python(seis, v, dx, dt, aperture)
    t_py = time.perf_counter() - t0
    print(f"Pure python {t_py:.3f}s")

    t0 = time.perf_counter()
    img_np = migrate_numpy(seis, v, dx, dt, aperture)
    t_np = time.perf_counter() - t0
    print(f"Numpy {t_np:.3f}s {t_py / t_np:.1f} faster than pure python")
    max_diff = np.max(np.abs(img_py - img_np))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    axes[0].imshow(seis.T, aspect="auto", cmap="seismic")
    axes[0].set_title("Input Zero-Offset Seismogram")
    axes[0].set_xlabel("Trace (x)")
    axes[0].set_ylabel("Time (t)")
    axes[1].imshow(img_np.T, aspect="auto", cmap="seismic")
    axes[1].set_title("Migrated Image")
    axes[1].set_xlabel("Trace index (x)")
    plt.tight_layout()
    plt.savefig("sanity_check.png", dpi=150)
    print("Saved sanity_check.png")