import time
import numpy as np
from numba import njit, prange
from data import generate_synthetic_data
from baseline import migrate_python, migrate_numpy

@njit
def migrate_numba_serial(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """One threded JIT"""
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
    """Multithreded JIT with prange"""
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

@njit(parallel=True, fastmath=True)
def migrate_numba_fastmath(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int
) -> np.ndarray:
    """Multithreded JIT with fastmath"""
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

if __name__ == "__main__":
    seis, v, params = generate_synthetic_data(n_traces=300, n_samples=400)
    dx, dt = params["dx"], params["dt"]
    aperture = 100
    t0 = time.perf_counter()
    _ = migrate_numba_serial(seis[:10, :10], v[:10], dx, dt, 5)
    _ = migrate_numba_parallel(seis[:10, :10], v[:10], dx, dt, 5)
    _ = migrate_numba_fastmath(seis[:10, :10], v[:10], dx, dt, 5)
    print(f"JIT compile overhead {time.perf_counter() - t0:.3f} s\n")
    t0 = time.perf_counter()
    img_py = migrate_python(seis, v, dx, dt, aperture)
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    img_np = migrate_numpy(seis, v, dx, dt, aperture)
    t_np = time.perf_counter() - t0
    t0 = time.perf_counter()
    img_nb_ser = migrate_numba_serial(seis, v, dx, dt, aperture)
    t_nb_ser = time.perf_counter() - t0
    t0 = time.perf_counter()
    img_nb_par = migrate_numba_parallel(seis, v, dx, dt, aperture)
    t_nb_par = time.perf_counter() - t0
    t0 = time.perf_counter()
    img_nb_fast = migrate_numba_fastmath(seis, v, dx, dt, aperture)
    t_nb_fast = time.perf_counter() - t0
    print(f"Pure python {t_py:.4f}s")
    print(f"Numpy {t_np:.4f}s {t_py / t_np:.1f} times faster than pure python")
    print(f"Numba @njit serial {t_nb_ser:.4f}s {t_py / t_nb_ser:.1f} times faster than pure python")
    print(f"Numba parallel prange {t_nb_par:.4f}s {t_py / t_nb_par:.1f} times faster than pure python")
    print(f"Numba fastmath {t_nb_fast:.4f}s {t_py / t_nb_fast:.1f} times faster than pure python\n")
    print(f"Diff parallel vs numpy {np.max(np.abs(img_nb_par - img_np)):.2e}")
    print(f"Diff fastmath vs numpy {np.max(np.abs(img_nb_fast - img_np)):.2e}")