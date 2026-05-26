from __future__ import annotations

import resource
from time import perf_counter

import psutil


def current_process() -> psutil.Process:
    return psutil.Process()


def prime_process_cpu_percent(process: psutil.Process) -> None:
    process.cpu_percent(interval=None)


def read_process_cpu_times(process: psutil.Process) -> dict[str, float]:
    cpu_times = process.cpu_times()
    user_s = float(cpu_times.user)
    system_s = float(cpu_times.system)
    return {
        "cpu_user_s": user_s,
        "cpu_system_s": system_s,
        "cpu_total_s": user_s + system_s,
    }


def read_process_context_switches(process: psutil.Process) -> dict[str, int]:
    context_switches = process.num_ctx_switches()
    return {
        "voluntary_ctx_switches": int(context_switches.voluntary),
        "involuntary_ctx_switches": int(context_switches.involuntary),
    }


def read_process_page_faults() -> dict[str, int]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "minor_page_faults": int(usage.ru_minflt),
        "major_page_faults": int(usage.ru_majflt),
    }


def read_process_thread_cpu_times(process: psutil.Process) -> dict[int, float]:
    return {
        thread.id: float(thread.user_time + thread.system_time)
        for thread in process.threads()
    }


def read_process_cpu_affinity(process: psutil.Process) -> tuple[int, ...]:
    try:
        return tuple(sorted(process.cpu_affinity()))
    except (AttributeError, NotImplementedError, psutil.Error):
        return ()


def read_process_resource_sample(
    process: psutil.Process,
    start_s: float,
    baseline_cpu_times: dict[str, float] | None = None,
    baseline_context_switches: dict[str, int] | None = None,
    include_context_switches: bool = True,
    include_thread_count: bool = True,
) -> dict[str, float | int | None]:
    cpu_times = read_process_cpu_times(process)
    if baseline_cpu_times is not None:
        cpu_times = {
            "cpu_user_s": max(
                0.0,
                cpu_times["cpu_user_s"] - baseline_cpu_times["cpu_user_s"],
            ),
            "cpu_system_s": max(
                0.0,
                cpu_times["cpu_system_s"] - baseline_cpu_times["cpu_system_s"],
            ),
            "cpu_total_s": max(
                0.0,
                cpu_times["cpu_total_s"] - baseline_cpu_times["cpu_total_s"],
            ),
        }

    context_switches = {
        "voluntary_ctx_switches": None,
        "involuntary_ctx_switches": None,
    }
    if include_context_switches:
        context_switches = read_process_context_switches(process)
        if baseline_context_switches is not None:
            context_switches = {
                "voluntary_ctx_switches": max(
                    0,
                    context_switches["voluntary_ctx_switches"]
                    - baseline_context_switches["voluntary_ctx_switches"],
                ),
                "involuntary_ctx_switches": max(
                    0,
                    context_switches["involuntary_ctx_switches"]
                    - baseline_context_switches["involuntary_ctx_switches"],
                ),
            }

    return {
        "time_s": perf_counter() - start_s,
        "rss_mb": process.memory_info().rss / 1024**2,
        "cpu_percent": process.cpu_percent(interval=None),
        "cpu_user_s": cpu_times["cpu_user_s"],
        "cpu_system_s": cpu_times["cpu_system_s"],
        "cpu_total_s": cpu_times["cpu_total_s"],
        "voluntary_ctx_switches": context_switches["voluntary_ctx_switches"],
        "involuntary_ctx_switches": context_switches["involuntary_ctx_switches"],
        "thread_count": process.num_threads() if include_thread_count else None,
    }
