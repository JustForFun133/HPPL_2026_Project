import numpy as np

def ricker_wavelet(t: np.ndarray, f0: float = 25.0) -> np.ndarray:
    """Riecker impulse with frequency = f_0"""
    pi_f_t = np.pi * f0 * t
    return (1.0 - 2.0 * pi_f_t**2) * np.exp(-(pi_f_t**2))
def generate_synthetic_data(
    n_traces: int = 200,
    n_samples: int = 250,
    dx: float = 10.0,
    dt: float = 0.004,
    f0: float = 25.0,
    v0: float = 2000.0,
    v_grad: float = 500.0,
):
    """
    Generating synthetic seismogram offset = 0 with 3 difractor
    Возвращает:
        seis: float64 (n_traces, n_samples) — input seismogram
        v:    float64 (n_samples,)          — velocity model 
        params: dict                        — grid params (dx, dt)
    """
    t_axis = np.arange(n_samples, dtype=np.float64) * dt
    v = v0 + v_grad * t_axis
    seis = np.zeros((n_traces, n_samples), dtype=np.float64)
    diffractors = [
        (int(n_traces * 0.25), int(n_samples * 0.30)),
        (int(n_traces * 0.50), int(n_samples * 0.50)),
        (int(n_traces * 0.75), int(n_samples * 0.70)),
    ]
    for ix_d, it_d in diffractors:
        t0_d = it_d * dt
        v_d = v[it_d]
        for ix in range(n_traces):
            dist = (ix - ix_d) * dx
            t_hyp = np.sqrt(t0_d**2 + (2.0 * dist / v_d) ** 2)
            seis[ix, :] += ricker_wavelet(t_axis - t_hyp, f0=f0)
    return seis, v, {"dx": dx, "dt": dt}