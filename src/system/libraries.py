from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def discover_available_libraries() -> dict[str, bool]:
    return {
        "openblas": is_openblas_available(),
        "mkl": is_mkl_available(),
    }


def is_openblas_available() -> bool:
    return _pkg_config_package_available("openblas")


def is_mkl_available() -> bool:
    mklroot = os.environ.get("MKLROOT")
    if not mklroot:
        return False

    mklroot_path = Path(mklroot)
    candidate_lib_dirs = (
        mklroot_path / "lib",
        mklroot_path / "lib" / "intel64",
    )
    return any(
        lib_dir.exists() and any(lib_dir.glob("libmkl_rt.*"))
        for lib_dir in candidate_lib_dirs
    )


def _pkg_config_package_available(package: str) -> bool:
    pkg_config = shutil.which("pkg-config")
    if pkg_config is None:
        return False
    try:
        result = subprocess.run(
            [pkg_config, "--exists", package],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0
