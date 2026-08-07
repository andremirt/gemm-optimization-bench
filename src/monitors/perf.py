from __future__ import annotations

import signal
import shutil
import subprocess
import time
from pathlib import Path

GENERIC_PERF_EVENTS = (
    "cycles",
    "instructions",
    "cache-references",
    "cache-misses",
    "L1-dcache-loads",
    "L1-dcache-load-misses",
    "LLC-loads",
    "LLC-load-misses",
    "dTLB-loads",
    "dTLB-load-misses",
)

CPU_CORE_DIAGNOSTIC_PERF_EVENTS = (
    "cpu_core/uops_executed.thread/u",
    "cpu_core/uops_issued.any/u",
    "cpu_core/resource_stalls.scoreboard/u",
    "cpu_core/resource_stalls.sb/u",
    "cpu_core/cycle_activity.stalls_l1d_miss/u",
    "cpu_core/cycle_activity.stalls_l2_miss/u",
)

MEMORY_BANDWIDTH_PERF_EVENTS = (
    "uncore_imc_free_running/data_read/",
    "uncore_imc_free_running/data_write/",
)

PERF_COUNTER_RESULT_KEYS = {
    "cycles": "cycles",
    "instructions": "instructions",
    "cache-references": "cache_references",
    "cache-misses": "cache_misses",
    "L1-dcache-loads": "l1d_loads",
    "L1-dcache-load-misses": "l1d_load_misses",
    "LLC-loads": "llc_loads",
    "LLC-load-misses": "llc_load_misses",
    "dTLB-loads": "dtlb_loads",
    "dTLB-load-misses": "dtlb_load_misses",
}

CPU_CORE_PERF_COUNTER_RESULT_KEYS = {
    "cpu_core/uops_executed.thread/u": "uops_executed",
    "cpu_core/uops_issued.any/u": "uops_issued",
    "cpu_core/resource_stalls.scoreboard/u": "resource_stalls_scoreboard",
    "cpu_core/resource_stalls.sb/u": "resource_stalls_store_buffer",
    "cpu_core/cycle_activity.stalls_l1d_miss/u": "stall_cycles_l1d_miss",
    "cpu_core/cycle_activity.stalls_l2_miss/u": "stall_cycles_l2_miss",
}


def _read_perf_event_paranoid() -> int | None:
    try:
        return int(Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip())
    except (OSError, ValueError):
        return None


def read_perf_status(timeout_s: float = 5.0) -> dict[str, bool | int | str | None]:
    perf_path = shutil.which("perf")
    perf_event_paranoid = _read_perf_event_paranoid()

    if perf_path is None:
        return {
            "perf_available": False,
            "perf_event_paranoid": perf_event_paranoid,
            "perf_stat_works": False,
            "perf_status": "perf executable not found",
        }

    try:
        completed = subprocess.run(
            [perf_path, "stat", "-e", "cycles", "--", "true"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "perf_available": True,
            "perf_event_paranoid": perf_event_paranoid,
            "perf_stat_works": False,
            "perf_status": "perf stat cycles probe timed out",
        }
    except OSError as exc:
        return {
            "perf_available": True,
            "perf_event_paranoid": perf_event_paranoid,
            "perf_stat_works": False,
            "perf_status": f"perf stat cycles probe failed: {exc}",
        }

    if completed.returncode == 0:
        perf_status = "ok"
        perf_stat_works = True
    else:
        status_lines = (completed.stderr or completed.stdout).strip().splitlines()
        perf_status = status_lines[0] if status_lines else "perf stat cycles probe failed"
        perf_stat_works = False

    return {
        "perf_available": True,
        "perf_event_paranoid": perf_event_paranoid,
        "perf_stat_works": perf_stat_works,
        "perf_status": perf_status,
    }


def _normalize_perf_event_name(event_name: str) -> str | None:
    normalized_event_name = event_name.strip()
    for perf_event_name in GENERIC_PERF_EVENTS + CPU_CORE_DIAGNOSTIC_PERF_EVENTS:
        if normalized_event_name == perf_event_name:
            return perf_event_name
        if normalized_event_name.endswith(f"/{perf_event_name}/"):
            return perf_event_name
    return None


def _parse_perf_counter_value(value_text: str) -> int | None:
    normalized_value_text = value_text.strip().replace(",", "")
    if not normalized_value_text or normalized_value_text.startswith("<"):
        return None
    try:
        return int(float(normalized_value_text))
    except ValueError:
        return None


def _parse_perf_float_value(value_text: str) -> float | None:
    normalized_value_text = value_text.strip().replace(",", "")
    if not normalized_value_text or normalized_value_text.startswith("<"):
        return None
    try:
        return float(normalized_value_text)
    except ValueError:
        return None


def _perf_size_unit_to_bytes(value: float, unit_text: str) -> int | None:
    normalized_unit = unit_text.strip().lower()
    multipliers = {
        "b": 1,
        "bytes": 1,
        "kib": 1024,
        "mib": 1024**2,
        "gib": 1024**3,
        "kb": 1000,
        "mb": 1000**2,
        "gb": 1000**3,
    }
    multiplier = multipliers.get(normalized_unit)
    if multiplier is None:
        return None
    return int(value * multiplier)


def parse_perf_stat_csv(stderr_text: str) -> dict[str, int]:
    counters: dict[str, int] = {}
    for line in stderr_text.splitlines():
        parts = line.split(",")
        if len(parts) < 3:
            continue

        counter_value = _parse_perf_counter_value(parts[0])
        event_name = _normalize_perf_event_name(parts[2])
        if counter_value is None or event_name is None:
            continue

        counters[event_name] = counters.get(event_name, 0) + counter_value

    return counters


def _normalize_memory_bandwidth_event_name(event_name: str) -> str | None:
    normalized_event_name = event_name.strip()
    if normalized_event_name == "uncore_imc_free_running/data_read/":
        return "dram_read_bytes"
    if normalized_event_name == "uncore_imc_free_running/data_write/":
        return "dram_write_bytes"
    return None


def parse_memory_bandwidth_perf_csv(stderr_text: str) -> dict[str, int]:
    counters: dict[str, int] = {}
    for line in stderr_text.splitlines():
        parts = line.split(",")
        if len(parts) < 3:
            continue

        counter_value = _parse_perf_float_value(parts[0])
        counter_key = _normalize_memory_bandwidth_event_name(parts[2])
        if counter_value is None or counter_key is None:
            continue

        counter_bytes = _perf_size_unit_to_bytes(counter_value, parts[1])
        if counter_bytes is None:
            continue

        counters[counter_key] = counters.get(counter_key, 0) + counter_bytes

    return counters


def start_perf_stat_for_pid(
    pid: int,
    events: tuple[str, ...] = GENERIC_PERF_EVENTS,
    startup_delay_s: float = 0.05,
) -> subprocess.Popen | None:
    perf_path = shutil.which("perf")
    if perf_path is None:
        return None

    try:
        process = subprocess.Popen(
            [
                perf_path,
                "stat",
                "-x,",
                "-e",
                ",".join(events),
                "-p",
                str(pid),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return None

    time.sleep(startup_delay_s)
    if process.poll() is not None:
        return process
    return process


def start_cpu_core_perf_stat_for_pid(
    pid: int,
    events: tuple[str, ...] = CPU_CORE_DIAGNOSTIC_PERF_EVENTS,
    startup_delay_s: float = 0.05,
) -> subprocess.Popen | None:
    perf_path = shutil.which("perf")
    if perf_path is None:
        return None

    try:
        process = subprocess.Popen(
            [
                perf_path,
                "stat",
                "-x,",
                "-e",
                ",".join(events),
                "-p",
                str(pid),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return None

    time.sleep(startup_delay_s)
    if process.poll() is not None:
        return process
    return process


def start_memory_bandwidth_perf_stat(
    events: tuple[str, ...] = MEMORY_BANDWIDTH_PERF_EVENTS,
    startup_delay_s: float = 0.05,
) -> subprocess.Popen | None:
    perf_path = shutil.which("perf")
    if perf_path is None:
        return None

    try:
        process = subprocess.Popen(
            [
                perf_path,
                "stat",
                "-x,",
                "-e",
                ",".join(events),
                "-a",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return None

    time.sleep(startup_delay_s)
    if process.poll() is not None:
        return process
    return process


def stop_perf_stat(
    process: subprocess.Popen | None,
    timeout_s: float = 5.0,
) -> dict[str, int | str | None]:
    if process is None:
        return {"perf_counter_status": "perf stat was not started"}

    if process.poll() is None:
        process.send_signal(signal.SIGINT)

    try:
        _stdout_text, stderr_text = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        _stdout_text, stderr_text = process.communicate()
        return {
            "perf_counter_status": "perf stat timed out while stopping",
        }

    counters = parse_perf_stat_csv(stderr_text)
    status_line = "ok" if counters else "no perf counters parsed"
    if not counters and stderr_text.strip():
        status_line = stderr_text.strip().splitlines()[0]

    return {
        **{
            result_key: counters.get(event_name)
            for event_name, result_key in PERF_COUNTER_RESULT_KEYS.items()
        },
        "perf_counter_status": status_line,
    }


def stop_cpu_core_perf_stat(
    process: subprocess.Popen | None,
    timeout_s: float = 5.0,
) -> dict[str, int | str | None]:
    if process is None:
        return {
            "cpu_core_perf_counter_status": "cpu_core perf stat was not started"
        }

    if process.poll() is None:
        process.send_signal(signal.SIGINT)

    try:
        _stdout_text, stderr_text = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        _stdout_text, stderr_text = process.communicate()
        return {
            "cpu_core_perf_counter_status": "cpu_core perf stat timed out while stopping",
        }

    counters = parse_perf_stat_csv(stderr_text)
    status_line = "ok" if counters else "no cpu_core perf counters parsed"
    if not counters and stderr_text.strip():
        status_line = stderr_text.strip().splitlines()[0]

    return {
        **{
            result_key: counters.get(event_name)
            for event_name, result_key in CPU_CORE_PERF_COUNTER_RESULT_KEYS.items()
        },
        "cpu_core_perf_counter_status": status_line,
    }


def stop_memory_bandwidth_perf_stat(
    process: subprocess.Popen | None,
    timeout_s: float = 5.0,
) -> dict[str, int | str | None]:
    if process is None:
        return {"memory_bandwidth_status": "memory bandwidth perf stat was not started"}

    if process.poll() is None:
        process.send_signal(signal.SIGINT)

    try:
        _stdout_text, stderr_text = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        _stdout_text, stderr_text = process.communicate()
        return {
            "memory_bandwidth_status": "memory bandwidth perf stat timed out while stopping",
        }

    counters = parse_memory_bandwidth_perf_csv(stderr_text)
    status_line = "ok" if counters else "no memory bandwidth counters parsed"
    if not counters and stderr_text.strip():
        status_line = stderr_text.strip().splitlines()[0]

    dram_read_bytes = counters.get("dram_read_bytes")
    dram_write_bytes = counters.get("dram_write_bytes")
    dram_total_bytes = (
        (dram_read_bytes or 0) + (dram_write_bytes or 0)
        if dram_read_bytes is not None or dram_write_bytes is not None
        else None
    )

    return {
        "dram_read_bytes": dram_read_bytes,
        "dram_write_bytes": dram_write_bytes,
        "dram_total_bytes": dram_total_bytes,
        "memory_bandwidth_status": status_line,
    }
