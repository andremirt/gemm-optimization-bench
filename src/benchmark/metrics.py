from math import isfinite

import numpy as np


def compute_gflops(m: int, k: int, n: int, elapsed_s: float) -> float:
    if elapsed_s <= 0.0:
        return 0.0

    flop_count = compute_flop_count(m, k, n)
    return flop_count / elapsed_s / 1.0e9


def compute_flop_count(m: int, k: int, n: int) -> float:
    return 2.0 * m * k * n


def compute_max_abs_error(
    a: np.ndarray,
    b: np.ndarray,
) -> float:
    return float(np.max(np.abs(a - b)))


def compute_effective_cpu_cores(cpu_total_s: float, elapsed_s: float) -> float:
    if elapsed_s <= 0.0:
        return 0.0
    return cpu_total_s / elapsed_s


def compute_avg_cpu_percent(cpu_total_s: float, elapsed_s: float) -> float:
    return compute_effective_cpu_cores(cpu_total_s, elapsed_s) * 100.0


def compute_selected_cpu_util_percent(
    effective_cpu_cores: float,
    selected_cpu_count: int,
) -> float:
    if selected_cpu_count <= 0:
        return 0.0
    return effective_cpu_cores / selected_cpu_count * 100.0


def compute_counter_delta(end_value: int, start_value: int) -> int:
    return max(0, end_value - start_value)


def compute_rate_per_s(delta: int | float, elapsed_s: float) -> float:
    if elapsed_s <= 0.0:
        return 0.0
    return float(delta) / elapsed_s


def compute_ratio(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    float_numerator = float(numerator)
    float_denominator = float(denominator)
    if (
        not isfinite(float_numerator)
        or not isfinite(float_denominator)
        or abs(float_denominator) < 1e-12
    ):
        return None
    return float_numerator / float_denominator


def compute_arithmetic_intensity_flops_per_byte(
    bytes_per_flop: int | float | None,
) -> float | None:
    return compute_ratio(1.0, bytes_per_flop)


def compute_flops_per_cycle(
    flop_count: int | float | None,
    cycles: int | float | None,
) -> float | None:
    return compute_ratio(flop_count, cycles)


def compute_instructions_per_flop(
    instructions: int | float | None,
    flop_count: int | float | None,
) -> float | None:
    return compute_ratio(instructions, flop_count)


def compute_vector_compute_efficiency_percent(
    flops_per_cycle: int | float | None,
    theoretical_flops_per_cycle: int | float | None,
) -> float | None:
    efficiency_fraction = compute_ratio(flops_per_cycle, theoretical_flops_per_cycle)
    if efficiency_fraction is None:
        return None
    return efficiency_fraction * 100.0


def compute_active_thread_count(
    previous_thread_cpu_times: dict[int, float],
    current_thread_cpu_times: dict[int, float],
    threshold_s: float = 0.0,
) -> int:
    return sum(
        1
        for thread_id, current_cpu_time_s in current_thread_cpu_times.items()
        if current_cpu_time_s - previous_thread_cpu_times.get(thread_id, 0.0)
        > threshold_s
    )
