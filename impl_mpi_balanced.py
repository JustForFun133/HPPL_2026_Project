import numpy as np
from mpi4py import MPI
from numba import njit
from data import generate_synthetic_data
from baseline import migrate_numpy

@njit
def migrate_cyclic_numba(
    seis: np.ndarray,
    v: np.ndarray,
    dx: float,
    dt: float,
    aperture: int,
    rank: int,
    size: int,
) -> np.ndarray:
    """Cyclical distribution - process is computing traces rank, rank + size and so on"""
    n_traces, n_samples = seis.shape
    local_n = (n_traces - 1 - rank) // size + 1 if rank < n_traces else 0
    local_img = np.zeros((local_n, n_samples), dtype=np.float64)
    for local_ix in range(local_n):
        ix = rank + local_ix * size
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
            local_img[local_ix, it0] = acc
    return local_img

def run_mpi_balanced(n_traces=600, n_samples=600, aperture=150, repeats=5):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    dx, dt = 10.0, 0.004
    if rank == 0:
        seis, v, params = generate_synthetic_data(
            n_traces=n_traces, n_samples=n_samples, dx=dx, dt=dt
        )
        dx, dt = params["dx"], params["dt"]
    else:
        seis = np.empty((n_traces, n_samples), dtype=np.float64)
        v = np.empty(n_samples, dtype=np.float64)
    counts_rows = [len(range(r, n_traces, size)) for r in range(size)]
    sendcounts = [c * n_samples for c in counts_rows]
    displs = [sum(sendcounts[:r]) for r in range(size)]
    gathered = np.empty((n_traces, n_samples), dtype=np.float64) if rank == 0 else None
    full_img = np.empty((n_traces, n_samples), dtype=np.float64) if rank == 0 else None
    seis_warm = np.zeros((10, 10), dtype=np.float64)
    v_warm = np.ones(10, dtype=np.float64) * 2000.0
    _ = migrate_cyclic_numba(seis_warm, v_warm, dx, dt, 3, rank, size)
    t_total_list, t_comp_min_list, t_comp_max_list, t_comm_list = [], [], [], []
    for _ in range(repeats):
        comm.Barrier()
        t0 = MPI.Wtime()
        comm.Bcast(seis, root=0)
        comm.Bcast(v, root=0)
        t1 = MPI.Wtime()
        local_img = migrate_cyclic_numba(seis, v, dx, dt, aperture, rank, size)
        t2 = MPI.Wtime()
        comm.Barrier()
        t3 = MPI.Wtime()
        comm.Gatherv(local_img, [gathered, sendcounts, displs, MPI.DOUBLE], root=0)
        if rank == 0:
            offset = 0
            for r in range(size):
                c = counts_rows[r]
                full_img[r::size, :] = gathered[offset : offset + c, :]
                offset += c
        comm.Barrier()
        t4 = MPI.Wtime()
        t_comp_local = t2 - t1
        t_comp_min = comm.reduce(t_comp_local, op=MPI.MIN, root=0)
        t_comp_max = comm.reduce(t_comp_local, op=MPI.MAX, root=0)
        if rank == 0:
            t_total_list.append(t4 - t0)
            t_comp_min_list.append(t_comp_min)
            t_comp_max_list.append(t_comp_max)
            t_comm_list.append((t1 - t0) + (t4 - t3))
    if rank == 0:
        t_tot = float(np.median(t_total_list))
        t_cmin = float(np.median(t_comp_min_list))
        t_cmax = float(np.median(t_comp_max_list))
        t_com = float(np.median(t_comm_list))
        ref = migrate_numpy(seis, v, dx, dt, aperture)
        diff = np.max(np.abs(full_img - ref))
        print(
            f"MPI balanced n={size} total {t_tot:.4f}s")
        print(f"Comp min/max {t_cmin:.4f}/{t_cmax:.4f}s")
        print(f"Pure comm {t_com:.4f}s {100 * t_com / t_tot:.1f}%")
        print(f"Max diff {diff:.2e}")
if __name__ == "__main__":
    run_mpi_balanced()