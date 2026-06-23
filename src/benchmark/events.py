from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class MethodTimingMetrics:
    elapsed_s: float
    gflops: float
    max_abs_error: float


@dataclass(frozen=True, slots=True)
class MethodSampleMetrics:
    peak_rss_mb: float | None
    process_thread_peak: int | None
    active_thread_peak: int | None


@dataclass(frozen=True, slots=True)
class MethodCpuMetrics:
    cpu_user_s: float | None
    cpu_system_s: float | None
    cpu_total_s: float | None
    avg_cpu_percent: float | None
    effective_cpu_cores: float | None
    selected_cpu_util_percent: float | None
    cpu_affinity_count: int | None
    cpu_affinity_matches_expected: bool | None


@dataclass(frozen=True, slots=True)
class MethodContextSwitchMetrics:
    voluntary_ctx_switches: int | None
    involuntary_ctx_switches: int | None
    voluntary_ctx_switches_per_s: float | None
    involuntary_ctx_switches_per_s: float | None


@dataclass(frozen=True, slots=True)
class MethodPageFaultMetrics:
    minor_page_faults: int | None
    major_page_faults: int | None
    minor_page_faults_per_s: float | None
    major_page_faults_per_s: float | None


@dataclass(frozen=True, slots=True)
class MethodPerfMetrics:
    perf_available: bool | None
    perf_event_paranoid: int | None
    perf_stat_works: bool | None
    perf_status: str | None
    perf_counter_status: str | None
    cpu_core_perf_counter_status: str | None
    cycles: int | None
    instructions: int | None
    uops_executed: int | None
    uops_issued: int | None
    resource_stalls_scoreboard: int | None
    resource_stalls_store_buffer: int | None
    stall_cycles_l1d_miss: int | None
    stall_cycles_l2_miss: int | None
    cache_references: int | None
    cache_misses: int | None
    l1d_loads: int | None
    l1d_load_misses: int | None
    llc_loads: int | None
    llc_load_misses: int | None
    dtlb_loads: int | None
    dtlb_load_misses: int | None
    ipc: float | None
    cycles_per_flop: float | None
    flops_per_cycle: float | None
    instructions_per_flop: float | None
    uops_executed_per_cycle: float | None
    uops_issued_per_cycle: float | None
    uops_executed_per_flop: float | None
    uops_issued_per_flop: float | None
    scoreboard_stalls_per_cycle: float | None
    store_buffer_stalls_per_cycle: float | None
    l1d_miss_stall_cycles_per_cycle: float | None
    l2_miss_stall_cycles_per_cycle: float | None
    cache_miss_rate: float | None
    l1d_miss_rate: float | None
    llc_miss_rate: float | None
    dtlb_miss_rate: float | None
    l1d_misses_per_gflop: float | None
    llc_misses_per_gflop: float | None
    dtlb_misses_per_gflop: float | None


@dataclass(frozen=True, slots=True)
class MethodMemoryBandwidthMetrics:
    memory_bandwidth_status: str | None
    dram_read_bytes: int | None
    dram_write_bytes: int | None
    dram_total_bytes: int | None
    dram_read_gb_s: float | None
    dram_write_gb_s: float | None
    dram_total_gb_s: float | None
    bytes_per_flop: float | None


def prepared_event(matrix_sizes_mb: dict[str, float], minimum_live_mb: float) -> dict:
    return {
        "type": "prepared",
        "matrix_sizes_mb": matrix_sizes_mb,
        "minimum_live_mb": minimum_live_mb,
    }


def reference_started_event() -> dict:
    return {
        "type": "reference_started",
    }


def reference_finished_event() -> dict:
    return {
        "type": "reference_finished",
    }


def method_worker_started_event(method: str, pid: int | None) -> dict:
    return {
        "type": "method_worker_started",
        "method": method,
        "pid": pid,
    }


def method_preparing_event(method: str) -> dict:
    return {
        "type": "method_preparing",
        "method": method,
    }


def method_warming_event(method: str, repeat: int, repeats: int) -> dict:
    return {
        "type": "method_warming",
        "method": method,
        "repeat": repeat,
        "repeats": repeats,
    }


def method_validating_event(method: str) -> dict:
    return {
        "type": "method_validating",
        "method": method,
    }


def method_started_event(method: str, repeat: int, repeats: int) -> dict:
    return {
        "type": "method_started",
        "method": method,
        "repeat": repeat,
        "repeats": repeats,
    }


def method_sample_event(
    method: str,
    time_s: float,
    rss_mb: float,
    cpu_percent: float,
    cpu_user_s: float | None,
    cpu_system_s: float | None,
    cpu_total_s: float | None,
    voluntary_ctx_switches: int | None,
    involuntary_ctx_switches: int | None,
    voluntary_ctx_switches_per_s: float | None,
    involuntary_ctx_switches_per_s: float | None,
    thread_count: int | None,
    active_thread_count: int | None,
) -> dict:
    return {
        "type": "method_sample",
        "method": method,
        "time_s": time_s,
        "rss_mb": rss_mb,
        "cpu_percent": cpu_percent,
        "cpu_user_s": cpu_user_s,
        "cpu_system_s": cpu_system_s,
        "cpu_total_s": cpu_total_s,
        "voluntary_ctx_switches": voluntary_ctx_switches,
        "involuntary_ctx_switches": involuntary_ctx_switches,
        "voluntary_ctx_switches_per_s": voluntary_ctx_switches_per_s,
        "involuntary_ctx_switches_per_s": involuntary_ctx_switches_per_s,
        "thread_count": thread_count,
        "active_thread_count": active_thread_count,
    }


def method_finished_event(
    method: str,
    timing: MethodTimingMetrics,
    samples: MethodSampleMetrics,
    cpu: MethodCpuMetrics,
    context_switches: MethodContextSwitchMetrics,
    page_faults: MethodPageFaultMetrics,
    perf: MethodPerfMetrics,
    memory_bandwidth: MethodMemoryBandwidthMetrics,
) -> dict:
    return {
        "type": "method_finished",
        "method": method,
        **asdict(timing),
        **asdict(samples),
        **asdict(cpu),
        **asdict(context_switches),
        **asdict(page_faults),
        **asdict(perf),
        **asdict(memory_bandwidth),
    }


def roofline_calibration_started_event() -> dict:
    return {
        "type": "roofline_calibration_started",
    }


def roofline_calibration_finished_event(calibration: dict[str, object]) -> dict:
    return {
        "type": "roofline_calibration_finished",
        "calibration": calibration,
    }


def roofline_calibration_failed_event(message: str) -> dict:
    return {
        "type": "roofline_calibration_failed",
        "message": message,
    }


def all_done_event() -> dict:
    return {
        "type": "all_done",
    }


def error_event(message: str, method: str | None = None) -> dict:
    payload = {
        "type": "error",
        "message": message,
    }
    if method is not None:
        payload["method"] = method
    return payload
