from __future__ import annotations

from src.system.sys_utils import run_command


def discover_gpus() -> list[dict]:
    gpu_entries = _discover_nvidia_gpus()
    gpu_entries.extend(_discover_lspci_gpus(gpu_entries))
    return gpu_entries


def _discover_nvidia_gpus() -> list[dict]:
    gpu_entries: list[dict] = []
    nvidia_output = run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    for line in nvidia_output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        gpu_entries.append(
            {
                "vendor": "NVIDIA",
                "name": parts[0],
                "driver_version": parts[1],
                "memory_mib": parts[2],
                "compute_capability": parts[3],
            }
        )

    return gpu_entries


def _discover_lspci_gpus(existing_gpus: list[dict]) -> list[dict]:
    gpu_entries: list[dict] = []
    lspci_output = run_command(["lspci"])
    for line in lspci_output.splitlines():
        if not _is_display_controller(line):
            continue
        if _is_duplicate_nvidia_gpu(line, existing_gpus):
            continue

        gpu_entries.append(
            {
                "vendor": _classify_lspci_vendor(line),
                "name": _lspci_gpu_name(line),
                "driver_version": "",
                "memory_mib": "",
                "compute_capability": "",
            }
        )

    return gpu_entries


def _is_display_controller(line: str) -> bool:
    lower_line = line.lower()
    return any(token in lower_line for token in ("vga", "3d controller", "display"))


def _is_duplicate_nvidia_gpu(line: str, existing_gpus: list[dict]) -> bool:
    lower_line = line.lower()
    return "nvidia" in lower_line and any(
        gpu["vendor"] == "NVIDIA" and gpu["name"] in line for gpu in existing_gpus
    )


def _classify_lspci_vendor(line: str) -> str:
    lower_line = line.lower()
    if "intel" in lower_line:
        return "Intel"
    if "amd" in lower_line or "advanced micro devices" in lower_line:
        return "AMD"
    if "nvidia" in lower_line:
        return "NVIDIA"
    return "Unknown"


def _lspci_gpu_name(line: str) -> str:
    return line.split(": ", 1)[1] if ": " in line else line
