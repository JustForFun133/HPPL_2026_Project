# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
from libc.math cimport sqrt
from cython.parallel cimport prange


def migrate_cython_serial(
    double[:, ::1] seis,
    double[::1] v,
    double dx,
    double dt,
    int aperture,
):
    """Onethreaded Cython"""
    cdef Py_ssize_t n_traces = seis.shape[0]
    cdef Py_ssize_t n_samples = seis.shape[1]
    cdef Py_ssize_t ix, it0, ixs, x_min, x_max, it
    cdef double t0, t0_sq, inv_v_sq, dist, t, ft, frac, acc
    cdef double inv_dt = 1.0 / dt

    image_np = np.zeros((n_traces, n_samples), dtype=np.float64)
    cdef double[:, ::1] image = image_np

    for ix in range(n_traces):
        x_min = ix - aperture
        if x_min < 0:
            x_min = 0
        x_max = ix + aperture + 1
        if x_max > n_traces:
            x_max = n_traces

        for it0 in range(n_samples):
            t0 = it0 * dt
            t0_sq = t0 * t0
            inv_v_sq = 4.0 / (v[it0] * v[it0])
            acc = 0.0

            for ixs in range(x_min, x_max):
                dist = (ix - ixs) * dx
                t = sqrt(t0_sq + dist * dist * inv_v_sq)
                ft = t * inv_dt
                it = <Py_ssize_t>ft
                if it < n_samples - 1:
                    frac = ft - it
                    acc += seis[ixs, it] * (1.0 - frac) + seis[ixs, it + 1] * frac

            image[ix, it0] = acc

    return image_np


def migrate_cython_openmp(
    double[:, ::1] seis,
    double[::1] v,
    double dx,
    double dt,
    int aperture,
):
    """Multithreaded Cythonv"""
    cdef Py_ssize_t n_traces = seis.shape[0]
    cdef Py_ssize_t n_samples = seis.shape[1]
    cdef Py_ssize_t ix, it0, ixs, x_min, x_max, it
    cdef double t0, t0_sq, inv_v_sq, dist, t, ft, frac, acc
    cdef double inv_dt = 1.0 / dt

    image_np = np.zeros((n_traces, n_samples), dtype=np.float64)
    cdef double[:, ::1] image = image_np

    for ix in prange(n_traces, nogil=True, schedule="guided"):
        x_min = ix - aperture
        if x_min < 0:
            x_min = 0
        x_max = ix + aperture + 1
        if x_max > n_traces:
            x_max = n_traces

        for it0 in range(n_samples):
            t0 = it0 * dt
            t0_sq = t0 * t0
            inv_v_sq = 4.0 / (v[it0] * v[it0])
            acc = 0.0

            for ixs in range(x_min, x_max):
                dist = (ix - ixs) * dx
                t = sqrt(t0_sq + dist * dist * inv_v_sq)
                ft = t * inv_dt
                it = <Py_ssize_t>ft
                if it < n_samples - 1:
                    frac = ft - it
                    acc = acc + seis[ixs, it] * (1.0 - frac) + seis[ixs, it + 1] * frac

            image[ix, it0] = acc

    return image_np