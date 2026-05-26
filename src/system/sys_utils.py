from __future__ import annotations

from pathlib import Path
import subprocess


def read_sysfs_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (ValueError, OSError):
        return None


def read_sysfs_str(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def run_command(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""
