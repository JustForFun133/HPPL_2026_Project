import cProfile
import pstats
from line_profiler import LineProfiler
from data import generate_synthetic_data
from baseline import migrate_python

if __name__ == "__main__":
    seis, v, params = generate_synthetic_data(n_traces=120, n_samples=150)
    dx, dt = params["dx"], params["dt"]
    aperture = 50
    print("cProfile with functions")
    profiler = cProfile.Profile()
    profiler.enable()
    migrate_python(seis, v, dx, dt, aperture)
    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats("tottime")
    stats.print_stats(10)
    print("line_profiler with lines")
    lp = LineProfiler()
    lp_wrapper = lp(migrate_python)
    lp_wrapper(seis, v, dx, dt, aperture)
    lp.print_stats()