import time
import numpy as np
from numba import njit, prange
from data import generate_synthetic_data
from baseline import migrate_numpy

@njit
def migrate_numba_serial(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """1. Default cycle orders + one thread"""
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
                t = np.sqrt(t0_sq + dist * dist * inv_v_sq)
                ft = t / dt
                it = int(ft)
                if it < n_samples - 1:
                    frac = ft - it
                    acc += seis[ixs, it] * (1.0 - frac) + seis[ixs, it + 1] * frac
            image[ix, it0] = acc
    return image

@njit(parallel=True)
def migrate_numba_parallel(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """Default cycle orders + multithreding"""
    n_traces, n_samples = seis.shape
    image = np.zeros((n_traces, n_samples), dtype=np.float64)
    for ix in prange(n_traces):
        x_min = max(0, ix - aperture)
        x_max = min(n_traces, ix + aperture + 1)
        for it0 in range(n_samples):
            t0 = it0 * dt
            t0_sq = t0 * t0
            inv_v_sq = 4.0 / (v[it0] * v[it0])
            acc = 0.0
            for ixs in range(x_min, x_max):
                dist = (ix - ixs) * dx
                t = np.sqrt(t0_sq + dist * dist * inv_v_sq)
                ft = t / dt
                it = int(ft)
                if it < n_samples - 1:
                    frac = ft - it
                    acc += seis[ixs, it] * (1.0 - frac) + seis[ixs, it + 1] * frac

            image[ix, it0] = acc
    return image

@njit(parallel=True)
def migrate_numba_cache_friendly(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """Cache-friendly cycles + precompute"""
    n_traces, n_samples = seis.shape
    image = np.zeros((n_traces, n_samples), dtype=np.float64)
    inv_dt = 1.0 / dt
    t0_sq = np.empty(n_samples, dtype=np.float64)
    inv_v_sq = np.empty(n_samples, dtype=np.float64)
    for it0 in range(n_samples):
        t0 = it0 * dt
        t0_sq[it0] = t0 * t0
        inv_v_sq[it0] = 4.0 / (v[it0] * v[it0])
    for ix in prange(n_traces):
        x_min = max(0, ix - aperture)
        x_max = min(n_traces, ix + aperture + 1)
        for ixs in range(x_min, x_max):
            dist = (ix - ixs) * dx
            dist_sq = dist * dist
            for it0 in range(n_samples):
                t = np.sqrt(t0_sq[it0] + dist_sq * inv_v_sq[it0])
                ft = t * inv_dt
                it = int(ft)
                if it < n_samples - 1:
                    frac = ft - it
                    image[ix, it0] += (
                        seis[ixs, it] * (1.0 - frac) + seis[ixs, it + 1] * frac
                    )
    return image

@njit(parallel=True, fastmath=True)
def migrate_numba_cache_friendly_fastmath(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """Cache-friendly cycles + fastmath"""
    n_traces, n_samples = seis.shape
    image = np.zeros((n_traces, n_samples), dtype=np.float64)
    inv_dt = 1.0 / dt
    t0_sq = np.empty(n_samples, dtype=np.float64)
    inv_v_sq = np.empty(n_samples, dtype=np.float64)
    for it0 in range(n_samples):
        t0 = it0 * dt
        t0_sq[it0] = t0 * t0
        inv_v_sq[it0] = 4.0 / (v[it0] * v[it0])
    for ix in prange(n_traces):
        x_min = max(0, ix - aperture)
        x_max = min(n_traces, ix + aperture + 1)
        for ixs in range(x_min, x_max):
            dist = (ix - ixs) * dx
            dist_sq = dist * dist
            for it0 in range(n_samples):
                t = np.sqrt(t0_sq[it0] + dist_sq * inv_v_sq[it0])
                ft = t * inv_dt
                it = int(ft)
                if it < n_samples - 1:
                    frac = ft - it
                    image[ix, it0] += (
                        seis[ixs, it] * (1.0 - frac) + seis[ixs, it + 1] * frac
                    )
    return image

def bench(fn, *args, repeats=7):
    times = []
    res = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn(*args)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), res

if __name__ == "__main__":
    seis, v, params = generate_synthetic_data(n_traces=600, n_samples=600)
    dx, dt = params["dx"], params["dt"]
    aperture = 150
    seis_warm = seis[:10, :10].copy()
    v_warm = v[:10].copy()
    for fn in (
        migrate_numba_serial,
        migrate_numba_parallel,
        migrate_numba_cache_friendly,
        migrate_numba_cache_friendly_fastmath,
    ):
        _ = fn(seis_warm, v_warm, dx, dt, 5)
    t_np, img_np = bench(migrate_numpy, seis, v, dx, dt, aperture, repeats=3)
    t_ser, _ = bench(migrate_numba_serial, seis, v, dx, dt, aperture, repeats=5)
    t_par, img_par = bench(migrate_numba_parallel, seis, v, dx, dt, aperture, repeats=7)
    t_cf, img_cf = bench(migrate_numba_cache_friendly, seis, v, dx, dt, aperture, repeats=7)
    t_cff, img_cff = bench(migrate_numba_cache_friendly_fastmath, seis, v, dx, dt, aperture, repeats=7)

    print(f"Grid 600x600, aperture: {aperture}\n")
    print(f"Numpy {t_np:.5f}s")
    print(f"Numba serial {t_ser:.5f}s {t_np / t_ser:.1f} times faster than numpy")
    print(f"Numba parallel {t_par:.5f}s {t_np / t_par:.1f} times faster than numpy")
    print(f"Numba cache-friendly {t_cf:.5f}s {t_np / t_cf:.1f} times faster than numpy")
    print(f"Numba cache-friendly + fastmath {t_cff:.5f}s {t_np / t_cff:.1f} times faster than numpy\n")
    print(f"Cache-friendly speedup over parallel {t_par / t_cf:.2f} times")
    print(f"Diff cache-friendly vs numpy {np.max(np.abs(img_cf - img_np)):.2e}")
    print(f"Diff cf + fastmath vs numpy {np.max(np.abs(img_cff - img_np)):.2e}")