from __future__ import annotations

import os
from pathlib import Path

import psutil

from src.system.sys_utils import read_sysfs_int, read_sysfs_str


CoreGroups = dict[tuple[int | None, int | None], list[dict]]


def discover_cpu_topology() -> dict:
    cpu_identity = _read_cpu_identity()
    logical_cpu_entries, core_groups = _read_logical_cpu_entries()
    host_online_cpu_ids = _host_online_cpu_ids(logical_cpu_entries)
    allowed_cpu_ids = _select_allowed_cpu_ids(host_online_cpu_ids)
    allowed_cpu_id_set = set(allowed_cpu_ids)

    _annotate_cpu_entries(logical_cpu_entries, core_groups, allowed_cpu_id_set)
    core_counts = _count_core_kinds(logical_cpu_entries)

    return {
        **cpu_identity,
        "register_info": _infer_register_info(cpu_identity["flags"]),
        "core_kind_summary": _summarize_core_kinds(
            [cpu for cpu in logical_cpu_entries if cpu["allowed"]]
        ),
        "host_logical_cpu_count": (
            psutil.cpu_count(logical=True) or len(logical_cpu_entries)
        ),
        "host_physical_core_count": psutil.cpu_count(logical=False) or len(core_groups),
        "logical_cpu_count": len(allowed_cpu_ids),
        "physical_core_count": _allowed_physical_core_count(logical_cpu_entries),
        "host_cpu_ids": host_online_cpu_ids,
        "allowed_cpu_ids": allowed_cpu_ids,
        "cpuset_restricted": set(allowed_cpu_ids) != set(host_online_cpu_ids),
        "p_core_count": core_counts["p_core_count"],
        "e_core_count": core_counts["e_core_count"],
        "host_p_core_count": core_counts["host_p_core_count"],
        "host_e_core_count": core_counts["host_e_core_count"],
        "topology": logical_cpu_entries,
        "affinity_presets": _build_affinity_presets(
            allowed_cpu_ids,
            logical_cpu_entries,
            core_counts["allowed_core_primary_cpu_ids"],
            core_counts["allowed_p_core_primary_cpu_ids"],
        ),
    }


def discover_cpu_cache_topology() -> list[dict]:
    cache_entries: dict[tuple[str, str, str, str], dict] = {}
    cpu_root = Path("/sys/devices/system/cpu")
    cpu_dirs = sorted(cpu_root.glob("cpu[0-9]*"), key=lambda path: int(path.name[3:]))

    for cpu_dir in cpu_dirs:
        cache_dirs = sorted((cpu_dir / "cache").glob("index*"))
        for cache_dir in cache_dirs:
            cache_entry = _read_cpu_cache_entry(cache_dir)
            if cache_entry is None:
                continue
            cache_key = (
                cache_entry["level"],
                cache_entry["type"],
                cache_entry["size"],
                cache_entry["shared_cpu_list"],
            )
            cache_entries.setdefault(cache_key, cache_entry)

    return sorted(
        cache_entries.values(),
        key=lambda entry: (
            int(entry["level"][1:]),
            entry["type"],
            entry["shared_cpu_list"],
        ),
    )


def compute_theoretical_flops_per_cycle_per_core(
    cpu_info: dict,
    dtype_name: str,
) -> int:
    return _flops_per_cycle_per_core(cpu_info["register_info"], dtype_name)


def compute_theoretical_flops_per_cycle(
    cpu_info: dict,
    dtype_name: str,
    cpu_ids: tuple[int, ...] | None = None,
    cpu_thread_count: int | None = None,
) -> float:
    selected_cores = _select_active_physical_cores(
        cpu_info,
        cpu_ids,
        cpu_thread_count,
        "base_mhz",
    )
    return sum(
        _flops_per_cycle_per_core_kind(
            cpu_info["register_info"],
            dtype_name,
            core_entry["core_kind"],
        )
        for core_entry in selected_cores
    )


def count_selected_physical_cores(
    cpu_info: dict,
    cpu_ids: tuple[int, ...] | None = None,
) -> int:
    return len(_select_active_physical_cores(cpu_info, cpu_ids, None, "base_mhz"))


def compute_theoretical_peak_gflops(
    cpu_info: dict,
    dtype_name: str,
    cpu_ids: tuple[int, ...] | None = None,
    cpu_thread_count: int | None = None,
    clock_mode: str = "base",
) -> float:
    if clock_mode == "base":
        selected_cores = _select_active_physical_cores(
            cpu_info, cpu_ids, cpu_thread_count, "base_mhz"
        )
        clock_field = "base_mhz"
    elif clock_mode == "max_turbo":
        selected_cores = _select_active_physical_cores(
            cpu_info, cpu_ids, 1, "max_mhz"
        )
        clock_field = "max_mhz"
    elif clock_mode == "all_turbo":
        selected_cores = _select_active_physical_cores(
            cpu_info, cpu_ids, cpu_thread_count, "max_mhz"
        )
        clock_field = "max_mhz"
    else:
        raise ValueError(f"Unsupported clock mode `{clock_mode}`.")

    return sum(
        ((core_entry[clock_field] or 0.0) / 1000.0)
        * _flops_per_cycle_per_core_kind(
            cpu_info["register_info"],
            dtype_name,
            core_entry["core_kind"],
        )
        for core_entry in selected_cores
    )


def compute_theoretical_peak_summary(
    cpu_info: dict,
    dtype_name: str,
    cpu_ids: tuple[int, ...] | None = None,
    cpu_thread_count: int | None = None,
) -> dict[str, float]:
    return {
        "base": compute_theoretical_peak_gflops(
            cpu_info,
            dtype_name,
            cpu_ids=cpu_ids,
            cpu_thread_count=cpu_thread_count,
            clock_mode="base",
        ),
        "max_turbo": compute_theoretical_peak_gflops(
            cpu_info,
            dtype_name,
            cpu_ids=cpu_ids,
            cpu_thread_count=cpu_thread_count,
            clock_mode="max_turbo",
        ),
        "all_turbo": compute_theoretical_peak_gflops(
            cpu_info,
            dtype_name,
            cpu_ids=cpu_ids,
            cpu_thread_count=cpu_thread_count,
            clock_mode="all_turbo",
        ),
    }


def format_cpu_id_list(cpu_ids: tuple[int, ...]) -> str:
    if not cpu_ids:
        return "-"
    return ", ".join(str(cpu_id) for cpu_id in cpu_ids)


def parse_cpu_affinity_spec(
    spec: str,
    allowed_cpu_ids: tuple[int, ...],
) -> tuple[int, ...]:
    normalized_spec = spec.strip()
    if not normalized_spec:
        raise ValueError("Custom CPU affinity is empty.")

    allowed_cpu_id_set = set(allowed_cpu_ids)
    parsed_cpu_id_set: set[int] = set()

    for part in normalized_spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start_cpu_id = int(start_text)
            end_cpu_id = int(end_text)
            if end_cpu_id < start_cpu_id:
                raise ValueError(f"Invalid CPU range `{token}`.")
            parsed_cpu_id_set.update(range(start_cpu_id, end_cpu_id + 1))
        else:
            parsed_cpu_id_set.add(int(token))

    invalid_cpu_ids = sorted(
        cpu_id for cpu_id in parsed_cpu_id_set if cpu_id not in allowed_cpu_id_set
    )
    if invalid_cpu_ids:
        invalid_cpu_text = ", ".join(str(cpu_id) for cpu_id in invalid_cpu_ids)
        raise ValueError(
            f"Custom CPU affinity contains invalid CPU ids: {invalid_cpu_text}."
        )

    if not parsed_cpu_id_set:
        raise ValueError("Custom CPU affinity did not produce any CPU ids.")

    return tuple(sorted(parsed_cpu_id_set))


def _read_cpu_identity() -> dict:
    try:
        cpuinfo_lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        cpuinfo_lines = []

    model_name = ""
    vendor_id = ""
    flags: list[str] = []
    for line in cpuinfo_lines:
        if line.startswith("model name") and not model_name:
            model_name = line.split(":", 1)[1].strip()
        elif line.startswith("vendor_id") and not vendor_id:
            vendor_id = line.split(":", 1)[1].strip()
        elif line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].strip().split()

    return {
        "vendor": vendor_id,
        "model_name": model_name,
        "flags": flags,
    }


def _read_logical_cpu_entries() -> tuple[list[dict], CoreGroups]:
    cpu_root = Path("/sys/devices/system/cpu")
    cpu_dirs = sorted(cpu_root.glob("cpu[0-9]*"), key=lambda path: int(path.name[3:]))
    logical_cpu_entries: list[dict] = []
    core_groups: CoreGroups = {}

    for cpu_dir in cpu_dirs:
        cpu_entry = _read_logical_cpu_entry(cpu_dir)
        logical_cpu_entries.append(cpu_entry)
        core_groups.setdefault(
            (cpu_entry["socket_id"], cpu_entry["core_id"]), []
        ).append(cpu_entry)

    return logical_cpu_entries, core_groups


def _read_logical_cpu_entry(cpu_dir: Path) -> dict:
    base_khz = read_sysfs_int(cpu_dir / "cpufreq/base_frequency")
    max_khz = read_sysfs_int(cpu_dir / "cpufreq/cpuinfo_max_freq")
    online_text = read_sysfs_str(cpu_dir / "online")

    return {
        "cpu_id": int(cpu_dir.name[3:]),
        "core_id": read_sysfs_int(cpu_dir / "topology/core_id"),
        "socket_id": read_sysfs_int(cpu_dir / "topology/physical_package_id"),
        "base_mhz": (base_khz / 1000.0) if base_khz is not None else None,
        "max_mhz": (max_khz / 1000.0) if max_khz is not None else None,
        "online": online_text != "0",
    }


def _host_online_cpu_ids(logical_cpu_entries: list[dict]) -> tuple[int, ...]:
    return tuple(cpu["cpu_id"] for cpu in logical_cpu_entries if cpu["online"])


def _select_allowed_cpu_ids(host_online_cpu_ids: tuple[int, ...]) -> tuple[int, ...]:
    process_allowed_cpu_ids = _get_process_allowed_cpu_ids(host_online_cpu_ids)
    allowed_cpu_id_set = set(process_allowed_cpu_ids).intersection(host_online_cpu_ids)
    return tuple(
        cpu_id for cpu_id in host_online_cpu_ids if cpu_id in allowed_cpu_id_set
    )


def _get_process_allowed_cpu_ids(
    fallback_cpu_ids: tuple[int, ...] = (),
) -> tuple[int, ...]:
    if hasattr(os, "sched_getaffinity"):
        try:
            return tuple(sorted(os.sched_getaffinity(0)))
        except OSError:
            pass
    return fallback_cpu_ids


def _annotate_cpu_entries(
    logical_cpu_entries: list[dict],
    core_groups: CoreGroups,
    allowed_cpu_id_set: set[int],
) -> None:
    mixed_siblings = _is_mixed_smt_topology(core_groups)

    for cpu_entry in logical_cpu_entries:
        core_group = core_groups[(cpu_entry["socket_id"], cpu_entry["core_id"])]
        sibling_cpu_ids = sorted(member["cpu_id"] for member in core_group)
        sibling_count = len(core_group)
        cpu_entry.update(
            {
                "sibling_count": sibling_count,
                "sibling_cpu_ids": sibling_cpu_ids,
                "allowed_sibling_cpu_ids": tuple(
                    cpu_id for cpu_id in sibling_cpu_ids if cpu_id in allowed_cpu_id_set
                ),
                "core_kind": _core_kind_for_sibling_count(
                    sibling_count, mixed_siblings
                ),
                "allowed": (
                    cpu_entry["online"] and cpu_entry["cpu_id"] in allowed_cpu_id_set
                ),
            }
        )


def _is_mixed_smt_topology(core_groups: CoreGroups) -> bool:
    return {len(group) for group in core_groups.values()} == {1, 2}


def _core_kind_for_sibling_count(sibling_count: int, mixed_siblings: bool) -> str:
    if not mixed_siblings:
        return "standard"
    if sibling_count > 1:
        return "P"
    return "E"


def _count_core_kinds(logical_cpu_entries: list[dict]) -> dict:
    core_counts = {
        "host_p_core_count": 0,
        "host_e_core_count": 0,
        "p_core_count": 0,
        "e_core_count": 0,
        "allowed_core_primary_cpu_ids": [],
        "allowed_p_core_primary_cpu_ids": [],
    }

    for cpu_entry in logical_cpu_entries:
        if not _is_primary_core_cpu(cpu_entry):
            continue
        _add_host_core_kind_count(core_counts, cpu_entry["core_kind"])
        _add_allowed_core_kind_count(core_counts, cpu_entry)

    return core_counts


def _is_primary_core_cpu(cpu_entry: dict) -> bool:
    return cpu_entry["cpu_id"] == cpu_entry["sibling_cpu_ids"][0]


def _add_host_core_kind_count(core_counts: dict, core_kind: str) -> None:
    if core_kind == "P":
        core_counts["host_p_core_count"] += 1
    elif core_kind == "E":
        core_counts["host_e_core_count"] += 1


def _add_allowed_core_kind_count(core_counts: dict, cpu_entry: dict) -> None:
    allowed_sibling_cpu_ids = cpu_entry["allowed_sibling_cpu_ids"]
    if not allowed_sibling_cpu_ids:
        return

    core_counts["allowed_core_primary_cpu_ids"].append(allowed_sibling_cpu_ids[0])
    if cpu_entry["core_kind"] == "P":
        core_counts["p_core_count"] += 1
        core_counts["allowed_p_core_primary_cpu_ids"].append(allowed_sibling_cpu_ids[0])
    elif cpu_entry["core_kind"] == "E":
        core_counts["e_core_count"] += 1


def _allowed_physical_core_count(logical_cpu_entries: list[dict]) -> int:
    return len(
        {
            (cpu["socket_id"], cpu["core_id"])
            for cpu in logical_cpu_entries
            if cpu["allowed"]
        }
    )


def _build_affinity_presets(
    allowed_cpu_ids: tuple[int, ...],
    logical_cpu_entries: list[dict],
    allowed_core_primary_cpu_ids: list[int],
    allowed_p_core_primary_cpu_ids: list[int],
) -> dict:
    p_cpu_ids = _allowed_cpu_ids_by_core_kind(logical_cpu_entries, "P")
    e_cpu_ids = _allowed_cpu_ids_by_core_kind(logical_cpu_entries, "E")
    affinity_presets = {
        "all": {"label": "All available logical CPUs", "cpu_ids": allowed_cpu_ids},
        "all_cores_smt_off": {
            "label": "All available cores (SMT off)",
            "cpu_ids": tuple(allowed_core_primary_cpu_ids),
        },
    }

    if p_cpu_ids:
        affinity_presets["p_cores_smt_off"] = {
            "label": "Available P-cores only (SMT off)",
            "cpu_ids": tuple(allowed_p_core_primary_cpu_ids),
        }
        affinity_presets["p_cores_smt_on"] = {
            "label": "Available P-cores only (SMT on)",
            "cpu_ids": p_cpu_ids,
        }
    if e_cpu_ids:
        affinity_presets["e_cores_only"] = {
            "label": "Available E-cores only",
            "cpu_ids": e_cpu_ids,
        }

    return affinity_presets


def _allowed_cpu_ids_by_core_kind(
    logical_cpu_entries: list[dict],
    core_kind: str,
) -> tuple[int, ...]:
    return tuple(
        cpu["cpu_id"]
        for cpu in logical_cpu_entries
        if cpu["allowed"] and cpu["core_kind"] == core_kind
    )


def _infer_register_info(flags: list[str]) -> dict:
    if "avx512f" in flags:
        widest_simd_bits = 512
        simd_isa = "AVX-512"
    elif "avx2" in flags:
        widest_simd_bits = 256
        simd_isa = "AVX2"
    elif "avx" in flags:
        widest_simd_bits = 256
        simd_isa = "AVX"
    elif "sse2" in flags:
        widest_simd_bits = 128
        simd_isa = "SSE2"
    else:
        widest_simd_bits = 64
        simd_isa = "scalar"

    return {
        "architecture": "x86_64",
        "scalar_register_bits": 64,
        "widest_simd_bits": widest_simd_bits,
        "simd_isa": simd_isa,
        "fma_supported": "fma" in flags,
    }


def _summarize_core_kinds(
    logical_cpu_entries: list[dict],
) -> dict[str, dict[str, float | int]]:
    core_kind_summary: dict[str, dict[str, float | int]] = {}
    seen_core_keys: set[tuple[str, int | None, int | None]] = set()

    for cpu_entry in logical_cpu_entries:
        core_key = (
            cpu_entry["core_kind"],
            cpu_entry["socket_id"],
            cpu_entry["core_id"],
        )
        if core_key in seen_core_keys:
            continue
        seen_core_keys.add(core_key)

        summary = core_kind_summary.setdefault(
            cpu_entry["core_kind"],
            {
                "core_count": 0,
                "base_mhz_values": [],
                "max_mhz_values": [],
            },
        )
        summary["core_count"] += 1
        if cpu_entry["base_mhz"] is not None:
            summary["base_mhz_values"].append(cpu_entry["base_mhz"])
        if cpu_entry["max_mhz"] is not None:
            summary["max_mhz_values"].append(cpu_entry["max_mhz"])

    for summary in core_kind_summary.values():
        base_values = summary.pop("base_mhz_values")
        max_values = summary.pop("max_mhz_values")
        summary["base_mhz"] = (
            sum(base_values) / len(base_values) if base_values else None
        )
        summary["max_mhz"] = max(max_values) if max_values else None

    return core_kind_summary


def _read_cpu_cache_entry(cache_dir: Path) -> dict | None:
    level = read_sysfs_str(cache_dir / "level")
    cache_type = read_sysfs_str(cache_dir / "type")
    size = read_sysfs_str(cache_dir / "size")
    shared_cpu_list = read_sysfs_str(cache_dir / "shared_cpu_list")
    if not all([level, cache_type, size, shared_cpu_list]):
        return None

    return {
        "level": f"L{level}",
        "type": cache_type,
        "size": size,
        "shared_cpu_list": shared_cpu_list,
    }


def _flops_per_cycle_per_core(register_info: dict, dtype_name: str) -> int:
    return _flops_per_cycle_per_core_kind(register_info, dtype_name, None)


def _flops_per_cycle_per_core_kind(
    register_info: dict,
    dtype_name: str,
    core_kind: str | None,
) -> int:
    if dtype_name not in {"float32", "float64"}:
        raise ValueError(f"Unsupported dtype `{dtype_name}` for peak estimate.")

    element_bits = 32 if dtype_name == "float32" else 64
    widest_simd_bits = register_info["widest_simd_bits"]
    simd_lanes = max(1, widest_simd_bits // element_bits)

    if register_info["simd_isa"] == "AVX2" and register_info["fma_supported"]:
        if core_kind == "E":
            return simd_lanes * 2
        return simd_lanes * 2 * 2
    elif register_info["fma_supported"]:
        return simd_lanes * 2
    return simd_lanes


def _build_physical_core_entries(cpu_info: dict) -> list[dict]:
    physical_core_entries: list[dict] = []
    seen_core_keys: set[tuple[int | None, int | None]] = set()

    for cpu_entry in sorted(cpu_info["topology"], key=lambda row: row["cpu_id"]):
        if not cpu_entry["online"]:
            continue

        core_key = (cpu_entry["socket_id"], cpu_entry["core_id"])
        if core_key in seen_core_keys:
            continue
        seen_core_keys.add(core_key)

        physical_core_entries.append(
            {
                "core_key": core_key,
                "core_kind": cpu_entry["core_kind"],
                "base_mhz": cpu_entry["base_mhz"],
                "max_mhz": cpu_entry["max_mhz"],
                "cpu_ids": tuple(sorted(cpu_entry["sibling_cpu_ids"])),
                "primary_cpu_id": min(cpu_entry["sibling_cpu_ids"]),
            }
        )

    return physical_core_entries


def _select_active_physical_cores(
    cpu_info: dict,
    cpu_ids: tuple[int, ...] | None,
    cpu_thread_count: int | None,
    clock_field: str,
) -> list[dict]:
    allowed_cpu_ids = (
        set(cpu_ids)
        if cpu_ids is not None
        else {
            cpu_entry["cpu_id"]
            for cpu_entry in cpu_info["topology"]
            if cpu_entry["online"]
        }
    )

    candidate_cores = [
        core_entry
        for core_entry in _build_physical_core_entries(cpu_info)
        if any(cpu_id in allowed_cpu_ids for cpu_id in core_entry["cpu_ids"])
    ]

    candidate_cores.sort(
        key=lambda core_entry: (
            -(core_entry[clock_field] or 0.0),
            core_entry["primary_cpu_id"],
        )
    )

    if cpu_thread_count is None:
        active_core_count = len(candidate_cores)
    else:
        active_core_count = min(cpu_thread_count, len(candidate_cores))

    return candidate_cores[:active_core_count]
