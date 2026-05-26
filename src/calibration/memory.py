from __future__ import annotations

import os
from contextlib import contextmanager
from time import perf_counter

import numpy as np
from numba import njit, prange, set_num_threads


DEFAULT_MIN_ARRAY_BYTES = 128 * 1024**2
DEFAULT_SAMPLE_COUNT = 25
DEFAULT_TOP_PERCENTILE = 95.0


@njit(cache=True, nogil=True, parallel=True, fastmath=True)
def _triad_kernel(a: np.ndarray, b: np.ndarray, c: np.ndarray, scalar) -> None:
    for index in prange(a.size):
        a[index] = b[index] + scalar * c[index]


def calibrate_memory_bandwidth(
    *,
    cpu_ids: tuple[int, ...] | list[int] | None,
    thread_count: int,
    dtype_name: str = "float64",
) -> dict[str, object]:
    dtype = np.dtype(dtype_name)
    element_count = max(1, DEFAULT_MIN_ARRAY_BYTES // dtype.itemsize)
    actual_array_bytes = element_count * dtype.itemsize
    bytes_per_sample = actual_array_bytes * 3

    with _temporary_affinity(cpu_ids):
        set_num_threads(max(1, int(thread_count)))
        a = np.empty(element_count, dtype=dtype)
        b = np.full(element_count, 1.0, dtype=dtype)
        c = np.full(element_count, 2.0, dtype=dtype)

        _triad_kernel(a, b, c, dtype.type(1.0001))

        sample_bandwidth_gb_s = []
        for sample_index in range(DEFAULT_SAMPLE_COUNT):
            scalar = dtype.type(1.0001 + sample_index * 1.0e-6)
            start_s = perf_counter()
            _triad_kernel(a, b, c, scalar)
            elapsed_s = perf_counter() - start_s
            sample_bandwidth_gb_s.append(bytes_per_sample / elapsed_s / 1.0e9)

    calibrated_bandwidth = _percentile(sample_bandwidth_gb_s, DEFAULT_TOP_PERCENTILE)

    return {
        "status": "ok",
        "kernel": "numba_triad",
        "dtype": dtype.name,
        "cpu_ids": tuple(cpu_ids or ()),
        "thread_count": int(thread_count),
        "bandwidth_gb_s": calibrated_bandwidth,
    }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    clamped_percentile = min(100.0, max(0.0, float(percentile)))
    rank = (clamped_percentile / 100.0) * (len(sorted_values) - 1)
    lower_index = int(rank)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    upper_weight = rank - lower_index
    return (
        sorted_values[lower_index] * (1.0 - upper_weight)
        + sorted_values[upper_index] * upper_weight
    )


@contextmanager
def _temporary_affinity(cpu_ids: tuple[int, ...] | list[int] | None):
    if not cpu_ids or not hasattr(os, "sched_setaffinity"):
        yield
        return

    previous_affinity = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, set(int(cpu_id) for cpu_id in cpu_ids))
        yield
    finally:
        os.sched_setaffinity(0, previous_affinity)
