import time
import numpy as np
from multiprocessing import Pool
from multiprocessing.shared_memory import SharedMemory
from data import generate_synthetic_data
from baseline import migrate_numpy

def _migrate_numpy_chunk(
    seis: np.ndarray, v: np.ndarray, dx: float, dt: float, aperture: int, x_start: int, x_end: int
) -> np.ndarray:
    """Numpy migration for cut traces(x_start, x_min)"""
    n_traces, n_samples = seis.shape
    out = np.zeros((x_end - x_start, n_samples), dtype=np.float64)
    t0_sq = (np.arange(n_samples, dtype=np.float64) * dt) ** 2
    inv_v_sq = 4.0 / (v**2)
    for k, ix in enumerate(range(x_start, x_end)):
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
        out[k, :] = np.sum(np.where(mask, vals, 0.0), axis=0)
    return out

def worker_pickle(args):
    """Var A: recieve copy seis via pickle in every task"""
    seis, v, dx, dt, aperture, x_start, x_end = args
    return _migrate_numpy_chunk(seis, v, dx, dt, aperture, x_start, x_end)

def worker_shm(args):
    """Var B: connects to already existed shared memory(zero-copy)"""
    shm_seis_name, seis_shape, shm_v_name, v_shape, dx, dt, aperture, x_start, x_end = args
    shm_s = SharedMemory(name=shm_seis_name)
    shm_v = SharedMemory(name=shm_v_name)
    try:
        seis = np.ndarray(seis_shape, dtype=np.float64, buffer=shm_s.buf)
        v = np.ndarray(v_shape, dtype=np.float64, buffer=shm_v.buf)
        return _migrate_numpy_chunk(seis, v, dx, dt, aperture, x_start, x_end)
    finally:
        shm_s.close()
        shm_v.close()

def make_chunks(n_traces: int, n_chunks: int):
    edges = np.linspace(0, n_traces, n_chunks + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_chunks)]

def bench_mp(seis, v, dx, dt, aperture, n_workers, n_chunks=40):
    chunks = make_chunks(seis.shape[0], n_chunks)
    t0 = time.perf_counter()
    with Pool(processes=n_workers) as pool:
        t_spawn = time.perf_counter() - t0
        tasks_pickle = [(seis, v, dx, dt, aperture, s, e) for s, e in chunks]
        t1 = time.perf_counter()
        res_pickle = np.vstack(pool.map(worker_pickle, tasks_pickle))
        t_pickle_warm = time.perf_counter() - t1
    t_pickle_cold = time.perf_counter() - t0
    shm_s = SharedMemory(create=True, size=seis.nbytes)
    shm_v = SharedMemory(create=True, size=v.nbytes)
    try:
        np.ndarray(seis.shape, dtype=np.float64, buffer=shm_s.buf)[:] = seis
        np.ndarray(v.shape, dtype=np.float64, buffer=shm_v.buf)[:] = v

        t0 = time.perf_counter()
        with Pool(processes=n_workers) as pool:
            tasks_shm = [
                (shm_s.name, seis.shape, shm_v.name, v.shape, dx, dt, aperture, s, e)
                for s, e in chunks
            ]
            t1 = time.perf_counter()
            res_shm = np.vstack(pool.map(worker_shm, tasks_shm))
            t_shm_warm = time.perf_counter() - t1
        t_shm_cold = time.perf_counter() - t0
    finally:
        shm_s.close()
        shm_s.unlink()
        shm_v.close()
        shm_v.unlink()
    return t_spawn, t_pickle_warm, t_pickle_cold, t_shm_warm, t_shm_cold, res_pickle, res_shm

if __name__ == "__main__":
    seis, v, params = generate_synthetic_data(n_traces=600, n_samples=600)
    dx, dt = params["dx"], params["dt"]
    aperture = 150

    t0 = time.perf_counter()
    ref = migrate_numpy(seis, v, dx, dt, aperture)
    t_ref = time.perf_counter() - t0
    print(f"Grid: 600x600, aperture: {aperture} Single-process numpy: {t_ref:.4f} s\n")

    for nw in (1, 2, 4, 8):
        t_sp, t_pw, t_pc, t_sw, t_sc, res_p, res_s = bench_mp(
            seis, v, dx, dt, aperture, n_workers=nw, n_chunks=40
        )
        diff = max(np.max(np.abs(res_p - ref)), np.max(np.abs(res_s - ref)))
        print(f"[MP n={nw}] spawn={t_sp:.3f}s")
        print(f"Pickle(warm/cold)={t_pw:.3f}/{t_pc:.3f}s")
        print(f"SHM(warm/cold)={t_sw:.3f}/{t_sc:.3f}s")
        print(f"Speedup(SHM warm)={t_ref / t_sw:.2f}x diff={diff:.1e}")