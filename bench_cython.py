import time
import numpy as np
from data import generate_synthetic_data
from baseline import migrate_numpy
from impl_cython import migrate_cython_serial, migrate_cython_openmp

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
    t_np, img_np = bench(migrate_numpy, seis, v, dx, dt, aperture, repeats=3)
    t_c_ser, img_c_ser = bench(migrate_cython_serial, seis, v, dx, dt, aperture, repeats=5)
    t_c_omp, img_c_omp = bench(migrate_cython_openmp, seis, v, dx, dt, aperture, repeats=7)
    print(f"Grid: 600x600, aperture: {aperture}\n")
    print(f"NumPy (reference):       {t_np:.5f} s (1.0x vs NumPy)")
    print(f"Cython (serial):         {t_c_ser:.5f} s ({t_np / t_c_ser:.1f}x vs NumPy)")
    print(f"Cython (OpenMP guided):  {t_c_omp:.5f} s ({t_np / t_c_omp:.1f}x vs NumPy)\n")
    print(f"OpenMP speedup vs serial: {t_c_ser / t_c_omp:.2f}x")
    print(f"Diff (serial vs NumPy):   {np.max(np.abs(img_c_ser - img_np)):.2e}")
    print(f"Diff (OpenMP vs NumPy):   {np.max(np.abs(img_c_omp - img_np)):.2e}")