from __future__ import annotations

from pathlib import Path

import psutil

from src.system.sys_utils import read_sysfs_str


def discover_memory() -> dict:
    virtual_memory = psutil.virtual_memory()
    swap_memory = psutil.swap_memory()

    cgroup_memory_limit_bytes = _read_cgroup_memory_bytes(
        (
            Path("/sys/fs/cgroup/memory.max"),
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        )
    )
    cgroup_memory_current_bytes = _read_cgroup_memory_bytes(
        (
            Path("/sys/fs/cgroup/memory.current"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        )
    )
    cgroup_swap_limit_bytes = _read_cgroup_memory_bytes(
        (
            Path("/sys/fs/cgroup/memory.swap.max"),
            Path("/sys/fs/cgroup/memory/memory.memsw.limit_in_bytes"),
        )
    )
    cgroup_swap_current_bytes = _read_cgroup_memory_bytes(
        (
            Path("/sys/fs/cgroup/memory.swap.current"),
            Path("/sys/fs/cgroup/memory/memory.memsw.usage_in_bytes"),
        )
    )

    pod_memory_limited = (
        cgroup_memory_limit_bytes is not None
        and cgroup_memory_limit_bytes < virtual_memory.total
    )
    if pod_memory_limited and cgroup_memory_current_bytes is not None:
        effective_total_bytes = cgroup_memory_limit_bytes
        effective_used_bytes = min(cgroup_memory_current_bytes, effective_total_bytes)
        effective_available_bytes = max(0, effective_total_bytes - effective_used_bytes)
        effective_percent = (
            effective_used_bytes / effective_total_bytes * 100.0
            if effective_total_bytes
            else 0.0
        )
        memory_source = "cgroup"
    else:
        effective_total_bytes = virtual_memory.total
        effective_used_bytes = virtual_memory.used
        effective_available_bytes = virtual_memory.available
        effective_percent = virtual_memory.percent
        memory_source = "host"

    return {
        "ram_total_gib": effective_total_bytes / 1024**3,
        "ram_available_gib": effective_available_bytes / 1024**3,
        "ram_used_gib": effective_used_bytes / 1024**3,
        "ram_percent": effective_percent,
        "ram_source": memory_source,
        "host_ram_total_gib": virtual_memory.total / 1024**3,
        "host_ram_available_gib": virtual_memory.available / 1024**3,
        "host_ram_used_gib": virtual_memory.used / 1024**3,
        "host_ram_percent": virtual_memory.percent,
        "pod_memory_limited": pod_memory_limited,
        "pod_memory_limit_gib": (
            cgroup_memory_limit_bytes / 1024**3
            if cgroup_memory_limit_bytes is not None
            else None
        ),
        "pod_memory_current_gib": (
            cgroup_memory_current_bytes / 1024**3
            if cgroup_memory_current_bytes is not None
            else None
        ),
        "swap_total_gib": swap_memory.total / 1024**3,
        "swap_used_gib": swap_memory.used / 1024**3,
        "cgroup_swap_limit_gib": (
            cgroup_swap_limit_bytes / 1024**3
            if cgroup_swap_limit_bytes is not None
            else None
        ),
        "cgroup_swap_current_gib": (
            cgroup_swap_current_bytes / 1024**3
            if cgroup_swap_current_bytes is not None
            else None
        ),
    }


def _read_cgroup_memory_bytes(paths: tuple[Path, ...]) -> int | None:
    for path in paths:
        raw_value = read_sysfs_str(path)
        if raw_value is None or raw_value == "max":
            continue
        try:
            value = int(raw_value)
        except ValueError:
            continue
        if value >= 2**60:
            continue
        return value
    return None
