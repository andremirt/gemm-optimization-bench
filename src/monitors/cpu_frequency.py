from __future__ import annotations

from pathlib import Path
from src.system.sys_utils import read_sysfs_int


def _read_current_cpu_mhz(cpu_id: int) -> float | None:
    cpu_dir = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq")
    current_khz = read_sysfs_int(cpu_dir / "scaling_cur_freq")
    if current_khz is None:
        current_khz = read_sysfs_int(cpu_dir / "cpuinfo_cur_freq")
    if current_khz is None:
        return None
    return current_khz / 1000.0


def _selected_physical_core_rows(
    cpu_info: dict,
    cpu_ids: tuple[int, ...] | None = None,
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

    selected_core_rows: list[dict] = []
    seen_core_keys: set[tuple[int | None, int | None]] = set()

    for cpu_entry in sorted(cpu_info["topology"], key=lambda row: row["cpu_id"]):
        if not cpu_entry["online"]:
            continue

        core_key = (cpu_entry["socket_id"], cpu_entry["core_id"])
        if core_key in seen_core_keys:
            continue
        if not any(cpu_id in allowed_cpu_ids for cpu_id in cpu_entry["sibling_cpu_ids"]):
            continue

        seen_core_keys.add(core_key)
        selected_core_rows.append(
            {
                "core_kind": cpu_entry["core_kind"],
                "primary_cpu_id": min(cpu_entry["sibling_cpu_ids"]),
            }
        )

    return selected_core_rows


def read_selected_cpu_frequency_summary(
    cpu_info: dict,
    cpu_ids: tuple[int, ...] | None = None,
) -> dict[str, float | int | None]:
    selected_cores = _selected_physical_core_rows(cpu_info, cpu_ids)
    frequency_values_by_kind: dict[str, list[float]] = {}
    all_frequency_values: list[float] = []

    for core_entry in selected_cores:
        current_mhz = _read_current_cpu_mhz(core_entry["primary_cpu_id"])
        if current_mhz is None:
            continue
        frequency_values_by_kind.setdefault(core_entry["core_kind"], []).append(current_mhz)
        all_frequency_values.append(current_mhz)

    def _average(kind_name: str) -> float | None:
        values = frequency_values_by_kind.get(kind_name, [])
        return (sum(values) / len(values)) if values else None

    avg_selected_mhz = (
        sum(all_frequency_values) / len(all_frequency_values)
        if all_frequency_values
        else None
    )

    return {
        "selected_physical_core_count": len(selected_cores),
        "avg_p_core_mhz": _average("P"),
        "avg_e_core_mhz": _average("E"),
        "avg_standard_core_mhz": _average("standard"),
        "min_selected_mhz": min(all_frequency_values, default=None),
        "avg_selected_mhz": avg_selected_mhz,
        "max_selected_mhz": max(all_frequency_values, default=None),
    }
