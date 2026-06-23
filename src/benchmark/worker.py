import os
import gc
import signal
import statistics
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
from threading import Event, Lock, Thread

import numpy as np

from src.benchmark.artifacts import (
    cleanup_run_dir,
    create_run_dir,
    load_inputs,
    load_reference,
    write_inputs,
    write_reference,
)
from src.benchmark.events import (
    MethodContextSwitchMetrics,
    MethodCpuMetrics,
    MethodMemoryBandwidthMetrics,
    MethodPageFaultMetrics,
    MethodPerfMetrics,
    MethodSampleMetrics,
    MethodTimingMetrics,
    all_done_event,
    error_event,
    method_preparing_event,
    method_finished_event,
    method_sample_event,
    method_started_event,
    method_validating_event,
    method_warming_event,
    method_worker_started_event,
    prepared_event,
    reference_finished_event,
    reference_started_event,
    roofline_calibration_failed_event,
    roofline_calibration_finished_event,
    roofline_calibration_started_event,
)
from src.benchmark.metrics import (
    compute_active_thread_count,
    compute_avg_cpu_percent,
    compute_counter_delta,
    compute_effective_cpu_cores,
    compute_flop_count,
    compute_flops_per_cycle,
    compute_gflops,
    compute_instructions_per_flop,
    compute_max_abs_error,
    compute_rate_per_s,
    compute_ratio,
    compute_selected_cpu_util_percent,
)
from src.calibration.memory import calibrate_memory_bandwidth
from src.methods.native_cleanup import clean_stale_native_builds
from src.methods.registry import get_method
from src.monitors.perf import (
    read_perf_status,
    start_cpu_core_perf_stat_for_pid,
    start_memory_bandwidth_perf_stat,
    start_perf_stat_for_pid,
    stop_cpu_core_perf_stat,
    stop_memory_bandwidth_perf_stat,
    stop_perf_stat,
)
from src.monitors.process import (
    current_process,
    prime_process_cpu_percent,
    read_process_context_switches,
    read_process_cpu_affinity,
    read_process_cpu_times,
    read_process_page_faults,
    read_process_resource_sample,
    read_process_thread_cpu_times,
)


_RUNTIME_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMBA_THREADING_LAYER",
    "MKL_THREADING_LAYER",
    "MKL_DYNAMIC",
)


def _record_process_sample(
    process,
    samples: list[dict[str, float | int | None]],
    start_s: float,
    baseline_cpu_times: dict[str, float],
    baseline_context_switches: dict[str, int] | None,
    thread_cpu_time_state: dict[str, dict[int, float]] | None,
    sample_lock: Lock,
    events,
    method_name: str,
    monitoring_profile: str,
) -> None:
    diagnostic_monitoring = monitoring_profile == "diagnostic"
    with sample_lock:
        sample = read_process_resource_sample(
            process,
            start_s,
            baseline_cpu_times,
            baseline_context_switches,
            include_context_switches=diagnostic_monitoring,
            include_thread_count=diagnostic_monitoring,
        )
        if diagnostic_monitoring and thread_cpu_time_state is not None:
            current_thread_cpu_times = read_process_thread_cpu_times(process)
            sample["active_thread_count"] = compute_active_thread_count(
                thread_cpu_time_state["previous"],
                current_thread_cpu_times,
            )
            thread_cpu_time_state["previous"] = current_thread_cpu_times
            sample["voluntary_ctx_switches_per_s"] = compute_rate_per_s(
                sample["voluntary_ctx_switches"],
                sample["time_s"],
            )
            sample["involuntary_ctx_switches_per_s"] = compute_rate_per_s(
                sample["involuntary_ctx_switches"],
                sample["time_s"],
            )
        else:
            sample["active_thread_count"] = None
            sample["voluntary_ctx_switches_per_s"] = None
            sample["involuntary_ctx_switches_per_s"] = None
        samples.append(sample)

    events.put(
        method_sample_event(
            method_name,
            sample["time_s"],
            sample["rss_mb"],
            sample["cpu_percent"],
            sample["cpu_user_s"],
            sample["cpu_system_s"],
            sample["cpu_total_s"],
            sample["voluntary_ctx_switches"],
            sample["involuntary_ctx_switches"],
            sample["voluntary_ctx_switches_per_s"],
            sample["involuntary_ctx_switches_per_s"],
            sample["thread_count"],
            sample["active_thread_count"],
        )
    )


def _sample_process_until_stopped(
    process,
    samples: list[dict[str, float | int | None]],
    start_s: float,
    baseline_cpu_times: dict[str, float],
    baseline_context_switches: dict[str, int] | None,
    thread_cpu_time_state: dict[str, dict[int, float]] | None,
    sample_lock: Lock,
    stop_event: Event,
    events,
    method_name: str,
    monitoring_profile: str,
    interval_s: float = 0.05,
) -> None:
    while not stop_event.wait(interval_s):
        _record_process_sample(
            process,
            samples,
            start_s,
            baseline_cpu_times,
            baseline_context_switches,
            thread_cpu_time_state,
            sample_lock,
            events,
            method_name,
            monitoring_profile,
        )


def _profile_method(
    method_name: str,
    method_run,
    a,
    b,
    c,
    events,
    selected_cpu_count: int,
    expected_cpu_ids: tuple[int, ...],
    monitoring_profile: str,
) -> dict[str, float | int | bool | None]:
    run_profile = _run_profiled_method(
        method_name,
        method_run,
        a,
        b,
        c,
        events,
        monitoring_profile,
    )
    elapsed_s = run_profile["elapsed_s"]
    flop_count = compute_flop_count(a.shape[0], a.shape[1], b.shape[1])

    return {
        "elapsed_s": elapsed_s,
        **_sample_metrics(
            run_profile["method_samples"],
            run_profile["standard_monitoring"],
        ),
        **_cpu_time_metrics(
            run_profile["start_cpu_times"],
            run_profile["end_cpu_times"],
            elapsed_s,
            selected_cpu_count,
        ),
        **_context_switch_metrics(
            run_profile["start_context_switches"],
            run_profile["end_context_switches"],
            elapsed_s,
        ),
        **_page_fault_metrics(
            run_profile["start_page_faults"],
            run_profile["end_page_faults"],
            elapsed_s,
        ),
        **run_profile["perf_status"],
        **_perf_counter_metrics(run_profile["perf_counters"], flop_count),
        **_memory_bandwidth_metrics(
            run_profile["memory_bandwidth_counters"],
            flop_count,
            elapsed_s,
        ),
        **_affinity_metrics(
            run_profile["actual_cpu_affinity"],
            expected_cpu_ids,
        ),
    }


def _run_profiled_method(
    method_name: str,
    method_run,
    a,
    b,
    c,
    events,
    monitoring_profile: str,
) -> dict[str, object]:
    if monitoring_profile in {"standard", "diagnostic"}:
        return _run_method_with_monitoring(
            method_name,
            method_run,
            a,
            b,
            c,
            events,
            monitoring_profile,
        )
    return _run_method_without_monitoring(method_run, a, b, c)


def _empty_perf_status() -> dict[str, object]:
    return {
        "perf_available": None,
        "perf_event_paranoid": None,
        "perf_stat_works": None,
        "perf_status": None,
    }


def _empty_perf_counters() -> dict[str, object]:
    return {
        "perf_counter_status": None,
        "cpu_core_perf_counter_status": None,
        "cycles": None,
        "instructions": None,
        "uops_executed": None,
        "uops_issued": None,
        "resource_stalls_scoreboard": None,
        "resource_stalls_store_buffer": None,
        "stall_cycles_l1d_miss": None,
        "stall_cycles_l2_miss": None,
        "cache_references": None,
        "cache_misses": None,
        "l1d_loads": None,
        "l1d_load_misses": None,
        "llc_loads": None,
        "llc_load_misses": None,
        "dtlb_loads": None,
        "dtlb_load_misses": None,
    }


def _empty_memory_bandwidth_counters() -> dict[str, object]:
    return {
        "memory_bandwidth_status": None,
        "dram_read_bytes": None,
        "dram_write_bytes": None,
        "dram_total_bytes": None,
    }


def _run_method_without_monitoring(method_run, a, b, c) -> dict[str, object]:
    method_start_s = perf_counter()
    method_run(a, b, c)
    return {
        "elapsed_s": perf_counter() - method_start_s,
        "standard_monitoring": False,
        "method_samples": [],
        "actual_cpu_affinity": (),
        "start_cpu_times": None,
        "end_cpu_times": None,
        "start_context_switches": None,
        "end_context_switches": None,
        "start_page_faults": None,
        "end_page_faults": None,
        "perf_status": _empty_perf_status(),
        "perf_counters": _empty_perf_counters(),
        "memory_bandwidth_counters": _empty_memory_bandwidth_counters(),
    }


def _run_method_with_monitoring(
    method_name: str,
    method_run,
    a,
    b,
    c,
    events,
    monitoring_profile: str,
) -> dict[str, object]:
    process = current_process()
    diagnostic_monitoring = monitoring_profile == "diagnostic"
    method_samples: list[dict[str, float | int | None]] = []
    actual_cpu_affinity = ()
    perf_status = _empty_perf_status()
    perf_counters = _empty_perf_counters()
    memory_bandwidth_counters = _empty_memory_bandwidth_counters()

    prime_process_cpu_percent(process)
    perf_process = None
    cpu_core_perf_process = None
    memory_bandwidth_process = None
    if diagnostic_monitoring:
        perf_status = read_perf_status()
        actual_cpu_affinity = read_process_cpu_affinity(process)
        if perf_status["perf_stat_works"]:
            perf_process = start_perf_stat_for_pid(os.getpid())
            cpu_core_perf_process = start_cpu_core_perf_stat_for_pid(os.getpid())
            memory_bandwidth_process = start_memory_bandwidth_perf_stat()

    start_cpu_times = read_process_cpu_times(process)
    start_page_faults = read_process_page_faults()
    if diagnostic_monitoring:
        start_context_switches = read_process_context_switches(process)
        thread_cpu_time_state = {"previous": read_process_thread_cpu_times(process)}
    else:
        start_context_switches = None
        thread_cpu_time_state = None

    sampling_stop_event = Event()
    sample_lock = Lock()
    method_start_s = perf_counter()

    _record_process_sample(
        process,
        method_samples,
        method_start_s,
        start_cpu_times,
        start_context_switches,
        thread_cpu_time_state,
        sample_lock,
        events,
        method_name,
        monitoring_profile,
    )
    sampler_thread = Thread(
        target=_sample_process_until_stopped,
        args=(
            process,
            method_samples,
            method_start_s,
            start_cpu_times,
            start_context_switches,
            thread_cpu_time_state,
            sample_lock,
            sampling_stop_event,
            events,
            method_name,
            monitoring_profile,
        ),
        daemon=True,
    )
    sampler_thread.start()

    method_run(a, b, c)
    elapsed_s = perf_counter() - method_start_s

    if diagnostic_monitoring and perf_process is not None:
        perf_counters = stop_perf_stat(perf_process)
    if diagnostic_monitoring and cpu_core_perf_process is not None:
        perf_counters.update(stop_cpu_core_perf_stat(cpu_core_perf_process))
    if diagnostic_monitoring and memory_bandwidth_process is not None:
        memory_bandwidth_counters = stop_memory_bandwidth_perf_stat(
            memory_bandwidth_process
        )

    end_cpu_times = read_process_cpu_times(process)
    end_page_faults = read_process_page_faults()
    if diagnostic_monitoring:
        end_context_switches = read_process_context_switches(process)
    else:
        end_context_switches = None

    _record_process_sample(
        process,
        method_samples,
        method_start_s,
        start_cpu_times,
        start_context_switches,
        thread_cpu_time_state,
        sample_lock,
        events,
        method_name,
        monitoring_profile,
    )
    sampling_stop_event.set()
    sampler_thread.join(timeout=1.0)

    return {
        "elapsed_s": elapsed_s,
        "standard_monitoring": True,
        "method_samples": method_samples,
        "actual_cpu_affinity": actual_cpu_affinity,
        "start_cpu_times": start_cpu_times,
        "end_cpu_times": end_cpu_times,
        "start_context_switches": start_context_switches,
        "end_context_switches": end_context_switches,
        "start_page_faults": start_page_faults,
        "end_page_faults": end_page_faults,
        "perf_status": perf_status,
        "perf_counters": perf_counters,
        "memory_bandwidth_counters": memory_bandwidth_counters,
    }


def _sample_metrics(
    method_samples: list[dict[str, float | int | None]],
    standard_monitoring: bool,
) -> dict[str, float | int | None]:
    peak_rss_mb = (
        max((sample["rss_mb"] for sample in method_samples), default=None)
        if standard_monitoring
        else None
    )
    process_thread_values = [
        int(sample["thread_count"])
        for sample in method_samples
        if sample.get("thread_count") is not None
    ]
    active_thread_values = [
        int(sample["active_thread_count"])
        for sample in method_samples
        if sample.get("active_thread_count") is not None
    ]
    return {
        "peak_rss_mb": peak_rss_mb,
        "process_thread_peak": max(process_thread_values)
        if process_thread_values
        else None,
        "active_thread_peak": max(active_thread_values)
        if active_thread_values
        else None,
    }


def _cpu_time_metrics(
    start_cpu_times: dict[str, float] | None,
    end_cpu_times: dict[str, float] | None,
    elapsed_s: float,
    selected_cpu_count: int,
) -> dict[str, float | None]:
    if start_cpu_times is not None and end_cpu_times is not None:
        cpu_user_s = max(
            0.0,
            end_cpu_times["cpu_user_s"] - start_cpu_times["cpu_user_s"],
        )
        cpu_system_s = max(
            0.0,
            end_cpu_times["cpu_system_s"] - start_cpu_times["cpu_system_s"],
        )
        cpu_total_s = cpu_user_s + cpu_system_s
        effective_cpu_cores = compute_effective_cpu_cores(cpu_total_s, elapsed_s)
        avg_cpu_percent = compute_avg_cpu_percent(cpu_total_s, elapsed_s)
        selected_cpu_util_percent = compute_selected_cpu_util_percent(
            effective_cpu_cores,
            selected_cpu_count,
        )
        return {
            "cpu_user_s": cpu_user_s,
            "cpu_system_s": cpu_system_s,
            "cpu_total_s": cpu_total_s,
            "avg_cpu_percent": avg_cpu_percent,
            "effective_cpu_cores": effective_cpu_cores,
            "selected_cpu_util_percent": selected_cpu_util_percent,
        }
    return {
        "cpu_user_s": None,
        "cpu_system_s": None,
        "cpu_total_s": None,
        "avg_cpu_percent": None,
        "effective_cpu_cores": None,
        "selected_cpu_util_percent": None,
    }


def _context_switch_metrics(
    start_context_switches: dict[str, int] | None,
    end_context_switches: dict[str, int] | None,
    elapsed_s: float,
) -> dict[str, float | int | None]:
    if start_context_switches is not None and end_context_switches is not None:
        voluntary_ctx_switches = compute_counter_delta(
            end_context_switches["voluntary_ctx_switches"],
            start_context_switches["voluntary_ctx_switches"],
        )
        involuntary_ctx_switches = compute_counter_delta(
            end_context_switches["involuntary_ctx_switches"],
            start_context_switches["involuntary_ctx_switches"],
        )
        voluntary_ctx_switches_per_s = compute_rate_per_s(
            voluntary_ctx_switches,
            elapsed_s,
        )
        involuntary_ctx_switches_per_s = compute_rate_per_s(
            involuntary_ctx_switches,
            elapsed_s,
        )
        return {
            "voluntary_ctx_switches": voluntary_ctx_switches,
            "involuntary_ctx_switches": involuntary_ctx_switches,
            "voluntary_ctx_switches_per_s": voluntary_ctx_switches_per_s,
            "involuntary_ctx_switches_per_s": involuntary_ctx_switches_per_s,
        }
    return {
        "voluntary_ctx_switches": None,
        "involuntary_ctx_switches": None,
        "voluntary_ctx_switches_per_s": None,
        "involuntary_ctx_switches_per_s": None,
    }


def _page_fault_metrics(
    start_page_faults: dict[str, int] | None,
    end_page_faults: dict[str, int] | None,
    elapsed_s: float,
) -> dict[str, float | int | None]:
    if start_page_faults is not None and end_page_faults is not None:
        minor_page_faults = compute_counter_delta(
            end_page_faults["minor_page_faults"],
            start_page_faults["minor_page_faults"],
        )
        major_page_faults = compute_counter_delta(
            end_page_faults["major_page_faults"],
            start_page_faults["major_page_faults"],
        )
        minor_page_faults_per_s = compute_rate_per_s(
            minor_page_faults,
            elapsed_s,
        )
        major_page_faults_per_s = compute_rate_per_s(
            major_page_faults,
            elapsed_s,
        )
        return {
            "minor_page_faults": minor_page_faults,
            "major_page_faults": major_page_faults,
            "minor_page_faults_per_s": minor_page_faults_per_s,
            "major_page_faults_per_s": major_page_faults_per_s,
        }
    return {
        "minor_page_faults": None,
        "major_page_faults": None,
        "minor_page_faults_per_s": None,
        "major_page_faults_per_s": None,
    }


def _perf_counter_metrics(
    perf_counters: dict[str, object],
    flop_count: int,
) -> dict[str, float | int | str | None]:
    ipc = compute_ratio(perf_counters["instructions"], perf_counters["cycles"])
    cycles_per_flop = compute_ratio(perf_counters["cycles"], flop_count)
    flops_per_cycle = compute_flops_per_cycle(
        flop_count,
        perf_counters["cycles"],
    )
    instructions_per_flop = compute_instructions_per_flop(
        perf_counters["instructions"],
        flop_count,
    )
    uops_executed_per_cycle = compute_ratio(
        perf_counters["uops_executed"],
        perf_counters["cycles"],
    )
    uops_issued_per_cycle = compute_ratio(
        perf_counters["uops_issued"],
        perf_counters["cycles"],
    )
    uops_executed_per_flop = compute_ratio(
        perf_counters["uops_executed"],
        flop_count,
    )
    uops_issued_per_flop = compute_ratio(
        perf_counters["uops_issued"],
        flop_count,
    )
    scoreboard_stalls_per_cycle = compute_ratio(
        perf_counters["resource_stalls_scoreboard"],
        perf_counters["cycles"],
    )
    store_buffer_stalls_per_cycle = compute_ratio(
        perf_counters["resource_stalls_store_buffer"],
        perf_counters["cycles"],
    )
    l1d_miss_stall_cycles_per_cycle = compute_ratio(
        perf_counters["stall_cycles_l1d_miss"],
        perf_counters["cycles"],
    )
    l2_miss_stall_cycles_per_cycle = compute_ratio(
        perf_counters["stall_cycles_l2_miss"],
        perf_counters["cycles"],
    )
    cache_miss_rate = compute_ratio(
        perf_counters["cache_misses"],
        perf_counters["cache_references"],
    )
    l1d_miss_rate = compute_ratio(
        perf_counters["l1d_load_misses"],
        perf_counters["l1d_loads"],
    )
    llc_miss_rate = compute_ratio(
        perf_counters["llc_load_misses"],
        perf_counters["llc_loads"],
    )
    dtlb_miss_rate = compute_ratio(
        perf_counters["dtlb_load_misses"],
        perf_counters["dtlb_loads"],
    )
    gflop_count = flop_count / 1.0e9
    l1d_misses_per_gflop = compute_ratio(
        perf_counters["l1d_load_misses"],
        gflop_count,
    )
    llc_misses_per_gflop = compute_ratio(
        perf_counters["llc_load_misses"],
        gflop_count,
    )
    dtlb_misses_per_gflop = compute_ratio(
        perf_counters["dtlb_load_misses"],
        gflop_count,
    )
    return {
        "perf_counter_status": perf_counters["perf_counter_status"],
        "cpu_core_perf_counter_status": perf_counters[
            "cpu_core_perf_counter_status"
        ],
        "cycles": perf_counters["cycles"],
        "instructions": perf_counters["instructions"],
        "uops_executed": perf_counters["uops_executed"],
        "uops_issued": perf_counters["uops_issued"],
        "resource_stalls_scoreboard": perf_counters[
            "resource_stalls_scoreboard"
        ],
        "resource_stalls_store_buffer": perf_counters[
            "resource_stalls_store_buffer"
        ],
        "stall_cycles_l1d_miss": perf_counters["stall_cycles_l1d_miss"],
        "stall_cycles_l2_miss": perf_counters["stall_cycles_l2_miss"],
        "cache_references": perf_counters["cache_references"],
        "cache_misses": perf_counters["cache_misses"],
        "l1d_loads": perf_counters["l1d_loads"],
        "l1d_load_misses": perf_counters["l1d_load_misses"],
        "llc_loads": perf_counters["llc_loads"],
        "llc_load_misses": perf_counters["llc_load_misses"],
        "dtlb_loads": perf_counters["dtlb_loads"],
        "dtlb_load_misses": perf_counters["dtlb_load_misses"],
        "ipc": ipc,
        "cycles_per_flop": cycles_per_flop,
        "flops_per_cycle": flops_per_cycle,
        "instructions_per_flop": instructions_per_flop,
        "uops_executed_per_cycle": uops_executed_per_cycle,
        "uops_issued_per_cycle": uops_issued_per_cycle,
        "uops_executed_per_flop": uops_executed_per_flop,
        "uops_issued_per_flop": uops_issued_per_flop,
        "scoreboard_stalls_per_cycle": scoreboard_stalls_per_cycle,
        "store_buffer_stalls_per_cycle": store_buffer_stalls_per_cycle,
        "l1d_miss_stall_cycles_per_cycle": l1d_miss_stall_cycles_per_cycle,
        "l2_miss_stall_cycles_per_cycle": l2_miss_stall_cycles_per_cycle,
        "cache_miss_rate": cache_miss_rate,
        "l1d_miss_rate": l1d_miss_rate,
        "llc_miss_rate": llc_miss_rate,
        "dtlb_miss_rate": dtlb_miss_rate,
        "l1d_misses_per_gflop": l1d_misses_per_gflop,
        "llc_misses_per_gflop": llc_misses_per_gflop,
        "dtlb_misses_per_gflop": dtlb_misses_per_gflop,
    }


def _memory_bandwidth_metrics(
    memory_bandwidth_counters: dict[str, object],
    flop_count: int,
    elapsed_s: float,
) -> dict[str, float | int | str | None]:
    dram_read_gb_s = compute_ratio(
        memory_bandwidth_counters["dram_read_bytes"],
        elapsed_s * 1.0e9,
    )
    dram_write_gb_s = compute_ratio(
        memory_bandwidth_counters["dram_write_bytes"],
        elapsed_s * 1.0e9,
    )
    dram_total_gb_s = compute_ratio(
        memory_bandwidth_counters["dram_total_bytes"],
        elapsed_s * 1.0e9,
    )
    bytes_per_flop = compute_ratio(
        memory_bandwidth_counters["dram_total_bytes"],
        flop_count,
    )
    return {
        "memory_bandwidth_status": memory_bandwidth_counters[
            "memory_bandwidth_status"
        ],
        "dram_read_bytes": memory_bandwidth_counters["dram_read_bytes"],
        "dram_write_bytes": memory_bandwidth_counters["dram_write_bytes"],
        "dram_total_bytes": memory_bandwidth_counters["dram_total_bytes"],
        "dram_read_gb_s": dram_read_gb_s,
        "dram_write_gb_s": dram_write_gb_s,
        "dram_total_gb_s": dram_total_gb_s,
        "bytes_per_flop": bytes_per_flop,
    }


def _affinity_metrics(
    actual_cpu_affinity: tuple[int, ...],
    expected_cpu_ids: tuple[int, ...],
) -> dict[str, int | bool | None]:
    expected_cpu_id_set = set(expected_cpu_ids)
    actual_cpu_affinity_set = set(actual_cpu_affinity)
    return {
        "cpu_affinity_count": len(actual_cpu_affinity) if actual_cpu_affinity else None,
        "cpu_affinity_matches_expected": (
            actual_cpu_affinity_set == expected_cpu_id_set
            if actual_cpu_affinity
            else None
        ),
    }


def _apply_cpu_affinity(cpu_ids: tuple[int, ...]) -> None:
    if hasattr(os, "sched_setaffinity") and hasattr(os, "sched_getaffinity"):
        requested_cpu_ids = set(cpu_ids)
        allowed_cpu_ids = set(os.sched_getaffinity(0))
        unavailable_cpu_ids = sorted(requested_cpu_ids - allowed_cpu_ids)
        if unavailable_cpu_ids:
            raise RuntimeError(
                "Requested CPU affinity includes CPUs outside this process "
                f"cpuset: {unavailable_cpu_ids}. Available CPUs: "
                f"{sorted(allowed_cpu_ids)}."
            )
        os.sched_setaffinity(0, requested_cpu_ids)
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpu_ids))


def _warmup_shapes(job, a, b) -> tuple[int, int, int]:
    warmup_m = job.warmup_m or job.m
    warmup_k = job.warmup_k or job.k
    warmup_n = job.warmup_n or job.n
    return (
        max(1, min(int(warmup_m), a.shape[0])),
        max(1, min(int(warmup_k), a.shape[1], b.shape[0])),
        max(1, min(int(warmup_n), b.shape[1])),
    )


def _select_profile(profiles: list[dict], aggregation_mode: str) -> dict:
    if not profiles:
        raise RuntimeError("No timed benchmark profiles were recorded.")

    if aggregation_mode == "best":
        return _best_profile(profiles)

    if aggregation_mode == "median":
        return _median_profile(profiles)

    if aggregation_mode == "mean":
        return _mean_profile(profiles)

    raise ValueError(f"Unsupported aggregation mode `{aggregation_mode}`.")


def _best_profile(profiles: list[dict]) -> dict:
    return min(profiles, key=lambda profile: profile["elapsed_s"])


def _median_profile(profiles: list[dict]) -> dict:
    median_elapsed = statistics.median(profile["elapsed_s"] for profile in profiles)
    return min(
        profiles,
        key=lambda profile: abs(profile["elapsed_s"] - median_elapsed),
    )


def _mean_profile(profiles: list[dict]) -> dict:
    return {
        key: _aggregate_profile_value([profile[key] for profile in profiles])
        for key in profiles[0].keys()
    }


def _aggregate_profile_value(values: list[object]) -> object:
    numeric_values = [
        value
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if len(numeric_values) == len(values):
        return sum(float(value) for value in numeric_values) / len(numeric_values)

    if all(value is None for value in values):
        return None

    if all(isinstance(value, bool) or value is None for value in values):
        bool_values = [value for value in values if value is not None]
        return all(bool_values) if bool_values else None

    non_null_values = [value for value in values if value is not None]
    return non_null_values[0] if non_null_values else None


def _runtime_env_for_method(job, method_name: str) -> dict[str, str]:
    method_options = _method_options(job, method_name)
    method_spec = get_method(_method_base_name(job, method_name))
    runtime_env = {
        "OMP_NUM_THREADS": str(job.cpu_thread_count),
        "OPENBLAS_NUM_THREADS": str(job.cpu_thread_count),
        "MKL_NUM_THREADS": str(job.cpu_thread_count),
        "NUMBA_NUM_THREADS": str(job.cpu_thread_count),
        "NUMBA_THREADING_LAYER": "omp",
    }
    if method_spec.runtime_env:
        runtime_env.update(method_spec.runtime_env)
    if method_spec.runtime_env_from_options:
        runtime_env.update(method_spec.runtime_env_from_options(method_options))
    return runtime_env


def _method_base_name(job, method_name: str) -> str:
    return getattr(job, "method_base_names", {}).get(method_name, method_name)


def _method_options(job, method_name: str) -> dict[str, str]:
    return dict(getattr(job, "method_options", {}).get(method_name, ()))


def _run_roofline_calibration(job, events) -> None:
    if job.monitoring_profile != "diagnostic":
        return

    events.put(roofline_calibration_started_event())
    try:
        calibration = calibrate_memory_bandwidth(
            cpu_ids=job.cpu_affinity_cpu_ids,
            thread_count=job.cpu_thread_count,
            dtype_name=job.dtype_name,
        )
        calibration.update(
            {
                "calibration_path": (
                    "src.calibration.memory.calibrate_memory_bandwidth"
                ),
            }
        )
        events.put(roofline_calibration_finished_event(calibration))
    except Exception as exc:
        events.put(roofline_calibration_failed_event(str(exc)))


def _run_child_process(ctx, target, args, runtime_env: dict[str, str]):
    previous_env = {key: os.environ.get(key) for key in _RUNTIME_ENV_KEYS}
    try:
        for key in _RUNTIME_ENV_KEYS:
            if key in runtime_env:
                os.environ[key] = runtime_env[key]
            else:
                os.environ.pop(key, None)
        child = ctx.Process(target=target, args=args)
        child.start()
        return child
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _reference_worker(job, run_dir_text: str, events) -> None:
    try:
        _apply_cpu_affinity(job.cpu_affinity_cpu_ids)
        events.put(reference_started_event())
        write_reference(Path(run_dir_text))
        events.put(reference_finished_event())
    except Exception as exc:
        events.put(error_event(str(exc), method="reference"))
        raise


def _method_worker(method_name: str, job, run_dir_text: str, events) -> None:
    try:
        _apply_cpu_affinity(job.cpu_affinity_cpu_ids)
        run_dir = Path(run_dir_text)
        a, b = load_inputs(run_dir, mmap_mode="r")
        c = np.zeros((job.m, job.n), dtype=np.dtype(job.dtype_name))
        method_options = _method_options(job, method_name)
        method_spec = get_method(_method_base_name(job, method_name))

        def run_selected_method(
            run_a: np.ndarray,
            run_b: np.ndarray,
            run_c: np.ndarray,
        ) -> None:
            method_spec.run(run_a, run_b, run_c, method_options)

        events.put(method_preparing_event(method_name))
        warmup_m, warmup_k, warmup_n = _warmup_shapes(job, a, b)
        warmup_a = np.ascontiguousarray(a[:warmup_m, :warmup_k])
        warmup_b = np.ascontiguousarray(b[:warmup_k, :warmup_n])
        warmup_c = np.zeros((warmup_m, warmup_n), dtype=np.dtype(job.dtype_name))
        prepare_a, prepare_b, prepare_c = (
            (warmup_a, warmup_b, warmup_c)
            if job.warmup_repeats > 0
            else (a, b, c)
        )
        if method_spec.prepare is not None:
            method_spec.prepare(prepare_a, prepare_b, prepare_c, method_options)

        for warmup_repeat in range(job.warmup_repeats):
            events.put(
                method_warming_event(
                    method_name,
                    warmup_repeat + 1,
                    job.warmup_repeats,
                )
            )
            warmup_c.fill(0)
            run_selected_method(warmup_a, warmup_b, warmup_c)

        del warmup_a, warmup_b, warmup_c, prepare_a, prepare_b, prepare_c
        gc.collect()

        profiles = []
        for timed_repeat in range(job.timed_repeats):
            events.put(
                method_started_event(
                    method_name,
                    timed_repeat + 1,
                    job.timed_repeats,
                ),
            )
            c.fill(0)
            profiles.append(
                _profile_method(
                    method_name,
                    run_selected_method,
                    a,
                    b,
                    c,
                    events,
                    job.cpu_thread_count,
                    job.cpu_affinity_cpu_ids,
                    job.monitoring_profile,
                )
            )

        events.put(method_validating_event(method_name))
        reference_output = load_reference(run_dir, mmap_mode="r")
        profile = _select_profile(profiles, job.aggregation_mode)
        gflops = compute_gflops(job.m, job.k, job.n, profile["elapsed_s"])
        max_abs_error = compute_max_abs_error(c, reference_output)

        events.put(
            method_finished_event(
                method_name,
                MethodTimingMetrics(
                    elapsed_s=profile["elapsed_s"],
                    gflops=gflops,
                    max_abs_error=max_abs_error,
                ),
                MethodSampleMetrics(
                    peak_rss_mb=profile["peak_rss_mb"],
                    process_thread_peak=profile["process_thread_peak"],
                    active_thread_peak=profile["active_thread_peak"],
                ),
                MethodCpuMetrics(
                    cpu_user_s=profile["cpu_user_s"],
                    cpu_system_s=profile["cpu_system_s"],
                    cpu_total_s=profile["cpu_total_s"],
                    avg_cpu_percent=profile["avg_cpu_percent"],
                    effective_cpu_cores=profile["effective_cpu_cores"],
                    selected_cpu_util_percent=profile[
                        "selected_cpu_util_percent"
                    ],
                    cpu_affinity_count=profile["cpu_affinity_count"],
                    cpu_affinity_matches_expected=profile[
                        "cpu_affinity_matches_expected"
                    ],
                ),
                MethodContextSwitchMetrics(
                    voluntary_ctx_switches=profile["voluntary_ctx_switches"],
                    involuntary_ctx_switches=profile[
                        "involuntary_ctx_switches"
                    ],
                    voluntary_ctx_switches_per_s=profile[
                        "voluntary_ctx_switches_per_s"
                    ],
                    involuntary_ctx_switches_per_s=profile[
                        "involuntary_ctx_switches_per_s"
                    ],
                ),
                MethodPageFaultMetrics(
                    minor_page_faults=profile["minor_page_faults"],
                    major_page_faults=profile["major_page_faults"],
                    minor_page_faults_per_s=profile["minor_page_faults_per_s"],
                    major_page_faults_per_s=profile["major_page_faults_per_s"],
                ),
                MethodPerfMetrics(
                    perf_available=profile["perf_available"],
                    perf_event_paranoid=profile["perf_event_paranoid"],
                    perf_stat_works=profile["perf_stat_works"],
                    perf_status=profile["perf_status"],
                    perf_counter_status=profile["perf_counter_status"],
                    cpu_core_perf_counter_status=profile[
                        "cpu_core_perf_counter_status"
                    ],
                    cycles=profile["cycles"],
                    instructions=profile["instructions"],
                    uops_executed=profile["uops_executed"],
                    uops_issued=profile["uops_issued"],
                    resource_stalls_scoreboard=profile[
                        "resource_stalls_scoreboard"
                    ],
                    resource_stalls_store_buffer=profile[
                        "resource_stalls_store_buffer"
                    ],
                    stall_cycles_l1d_miss=profile["stall_cycles_l1d_miss"],
                    stall_cycles_l2_miss=profile["stall_cycles_l2_miss"],
                    cache_references=profile["cache_references"],
                    cache_misses=profile["cache_misses"],
                    l1d_loads=profile["l1d_loads"],
                    l1d_load_misses=profile["l1d_load_misses"],
                    llc_loads=profile["llc_loads"],
                    llc_load_misses=profile["llc_load_misses"],
                    dtlb_loads=profile["dtlb_loads"],
                    dtlb_load_misses=profile["dtlb_load_misses"],
                    ipc=profile["ipc"],
                    cycles_per_flop=profile["cycles_per_flop"],
                    flops_per_cycle=profile["flops_per_cycle"],
                    instructions_per_flop=profile["instructions_per_flop"],
                    uops_executed_per_cycle=profile[
                        "uops_executed_per_cycle"
                    ],
                    uops_issued_per_cycle=profile["uops_issued_per_cycle"],
                    uops_executed_per_flop=profile["uops_executed_per_flop"],
                    uops_issued_per_flop=profile["uops_issued_per_flop"],
                    scoreboard_stalls_per_cycle=profile[
                        "scoreboard_stalls_per_cycle"
                    ],
                    store_buffer_stalls_per_cycle=profile[
                        "store_buffer_stalls_per_cycle"
                    ],
                    l1d_miss_stall_cycles_per_cycle=profile[
                        "l1d_miss_stall_cycles_per_cycle"
                    ],
                    l2_miss_stall_cycles_per_cycle=profile[
                        "l2_miss_stall_cycles_per_cycle"
                    ],
                    cache_miss_rate=profile["cache_miss_rate"],
                    l1d_miss_rate=profile["l1d_miss_rate"],
                    llc_miss_rate=profile["llc_miss_rate"],
                    dtlb_miss_rate=profile["dtlb_miss_rate"],
                    l1d_misses_per_gflop=profile["l1d_misses_per_gflop"],
                    llc_misses_per_gflop=profile["llc_misses_per_gflop"],
                    dtlb_misses_per_gflop=profile["dtlb_misses_per_gflop"],
                ),
                MethodMemoryBandwidthMetrics(
                    memory_bandwidth_status=profile["memory_bandwidth_status"],
                    dram_read_bytes=profile["dram_read_bytes"],
                    dram_write_bytes=profile["dram_write_bytes"],
                    dram_total_bytes=profile["dram_total_bytes"],
                    dram_read_gb_s=profile["dram_read_gb_s"],
                    dram_write_gb_s=profile["dram_write_gb_s"],
                    dram_total_gb_s=profile["dram_total_gb_s"],
                    bytes_per_flop=profile["bytes_per_flop"],
                ),
            )
        )
    except Exception as exc:
        events.put(error_event(str(exc), method=method_name))
        raise


def benchmark_worker(job, events) -> None:
    current_method = None
    active_child = None
    run_dir = None

    def terminate_child(child, *, timeout_s=2.0):
        if child is None or not child.is_alive():
            return
        child.terminate()
        child.join(timeout=timeout_s)
        if child.is_alive():
            child.kill()
            child.join(timeout=timeout_s)

    def terminate_active_child(_signum=None, _frame=None):
        terminate_child(active_child)
        cleanup_run_dir(run_dir)
        raise SystemExit(143)

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, terminate_active_child)

    try:
        _apply_cpu_affinity(job.cpu_affinity_cpu_ids)
        clean_stale_native_builds(
            job.methods,
            getattr(job, "method_base_names", {}),
            getattr(job, "method_options", {}),
        )
        run_dir = create_run_dir()
        write_inputs(run_dir, job.m, job.k, job.n, job.dtype_name)
        events.put(prepared_event(job.matrix_sizes_mb, job.minimum_live_mb))

        ctx = mp.get_context("spawn")
        reference_env = {
            "OMP_NUM_THREADS": str(job.cpu_thread_count),
            "OPENBLAS_NUM_THREADS": str(job.cpu_thread_count),
            "MKL_NUM_THREADS": str(job.cpu_thread_count),
        }
        active_child = _run_child_process(
            ctx,
            _reference_worker,
            (job, str(run_dir), events),
            reference_env,
        )
        active_child.join()
        if active_child.exitcode != 0:
            raise RuntimeError(f"Reference worker exited with code {active_child.exitcode}.")
        active_child = None

        for method_name in job.methods:
            current_method = method_name
            active_child = _run_child_process(
                ctx,
                _method_worker,
                (method_name, job, str(run_dir), events),
                _runtime_env_for_method(job, method_name),
            )
            events.put(method_worker_started_event(method_name, active_child.pid))
            active_child.join()
            if active_child.exitcode != 0:
                raise RuntimeError(
                    f"Method worker `{method_name}` exited with code "
                    f"{active_child.exitcode}."
                )
            active_child = None

        _run_roofline_calibration(job, events)
        events.put(all_done_event())
    except SystemExit:
        raise
    except Exception as exc:
        events.put(error_event(str(exc), method=current_method))
        raise
    finally:
        terminate_child(active_child)
        cleanup_run_dir(run_dir)
