# 2D Kirchhoff Time Migration — High Performance Python Lab (HPPL 2026)

Benchmarking and optimizing **2D Zero-Offset Kirchhoff Time Migration** in Python across vectorization, multiprocessing, distributed computing, JIT, and AOT compilation with OpenMP.

**Authors:** Ivan Pekshev, Maksim Prusakov

---

## 1. Problem Overview

Kirchhoff time migration reconstructs subsurface reflector positions by summing seismic amplitudes along theoretical diffraction hyperbolas:

$$t = \sqrt{t_0^2 + \frac{4(x - x_s)^2}{v(t_0)^2}}$$

For each output grid point $(x, t_0)$, the algorithm integrates over an aperture window of $\pm 150$ traces ($301$ traces total) with sub-sample linear interpolation, resulting in $\mathcal{O}(N_x \cdot N_t \cdot A)$ computational complexity (~108M stencil operations on a $600 \times 600$ grid).

---

## 2. Benchmark Results ($600 \times 600$ Grid, Aperture = 150)

**Test Hardware:** Intel Core i5-13420H (4P + 4E cores, 2.10 GHz), 16 GB RAM (4267 MT/s).

| Implementation | Execution Time (s) | Speedup vs. Python | Speedup vs. NumPy | Max Diff vs. NumPy |
| :--- | :---: | :---: | :---: | :---: |
| Pure Python (3 nested loops) | 48.6200 | 1.0× | 0.06× | 0.0 |
| NumPy (2D vectorized slice) | 3.0099 | 16.2× | 1.0× | 0.0 (ref) |
| Multiprocessing (`Pool`, `n=8`) | 1.6990 | 28.6× | 1.8× | 0.0 |
| Multiprocessing (`SharedMemory`, `n=8`) | 1.6610 | 29.3× | 1.8× | 0.0 |
| Numba (`@njit`, serial) | 0.3647 | 133.3× | 8.3× | ~1.65e-12 |
| Cython (serial) | 0.3173 | 153.2× | 9.5× | ~1.65e-12 |
| Numba (`cache-friendly` + `prange`) | 0.1146 | 424.3× | 26.3× | ~1.65e-12 |
| Numba (`prange` parallel) | 0.1086 | 447.7× | 27.7× | ~1.65e-12 |
| MPI + Numba (`n=8`) | 0.1060 | 458.7× | 28.4× | ~1.65e-12 |
| **Cython + OpenMP (`schedule="guided"`)** | **0.0647** | **751.5×** | **46.5×** | **~1.65e-12** |

### Key Insights & Pitfalls Discovered
* **Numba JIT Warmup Layout:** Warming up on a non-contiguous slice (`seis[:10, :10]`, `A`-layout) triggers silent recompilation on the full `C`-contiguous array inside the timed region; `.copy()` eliminates this ~0.8 s overhead.
* **NumPy 3D Memory Explosion:** Full 3D broadcasting increases peak RAM delta by **103.6×** on a $160 \times 160$ grid (+249.7 MB vs. +2.4 MB in 2D) and requires ~1.61 GB per `float64` array on $600 \times 600$.
* **Registers vs. Cache:** Standard Numba `prange` outperforms the `cache-friendly` loop order because accumulating `acc` in a CPU register avoids repeated memory read-modify-write traffic, while the entire $600 \times 600$ seismogram (2.88 MB) already fits in L3 cache.
* **MPI Load Imbalance vs. Communication:** Clipped apertures near grid boundaries caused 35.4% barrier wait in block MPI; cyclic distribution balanced the workload and proved true MPI communication overhead is under 2.7%.

---

## 3. Repository Structure

* `data.py` — synthetic zero-offset seismogram and velocity profile generator.
* `baseline.py` — Pure Python and 2D NumPy reference implementations + sanity check.
* `profile_baseline.py` / `profile_memory.py` — `cProfile`, `line_profiler`, and `memory_profiler` diagnostics (2D vs. 3D NumPy).
* `impl_numba.py` / `impl_numba_faster.py` — Numba `@njit` serial, `prange`, `fastmath`, and cache-friendly implementations.
* `impl_mp.py` — `multiprocessing` benchmarks (`Pool` + `pickle` vs. `SharedMemory`).
* `impl_mpi.py` / `impl_mpi_balanced.py` — `mpi4py` + Numba distributed implementations (block vs. cyclic distribution).
* `impl_cython.pyx` / `setup.py` / `bench_cython.py` — Cython serial and OpenMP (`guided` schedule) extension and benchmark.
* `plot.py` — script generating all presentation figures (`plot_1` – `plot_4`).
* `2D Kirchhoff Migration HPC_2.pptx` — final defense presentation.

---

## 4. How to Run

### Install Dependencies
```bash
pip install numpy numba cython mpi4py matplotlib line_profiler memory_profiler
