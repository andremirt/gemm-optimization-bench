from __future__ import annotations

import os
from ctypes.util import find_library
from pathlib import Path


def discover_available_openmp_runtimes() -> dict[str, bool]:
    return {
        "gnu_openmp": is_gnu_openmp_available(),
        "intel_openmp": is_intel_openmp_available(),
    }


def is_gnu_openmp_available() -> bool:
    return _runtime_library_available(("gomp",), ("libgomp.so*",))


def is_intel_openmp_available() -> bool:
    return _runtime_library_available(("iomp5",), ("libiomp5.so*", "libiomp5md.*"))


def _runtime_library_available(
    library_names: tuple[str, ...],
    filename_patterns: tuple[str, ...],
) -> bool:
    if any(find_library(library_name) for library_name in library_names):
        return True

    for search_dir in _library_search_dirs():
        if any(search_dir.glob(pattern) for pattern in filename_patterns):
            return True
    return False


def _library_search_dirs() -> tuple[Path, ...]:
    search_dirs = []
    for env_name in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        for raw_path in os.environ.get(env_name, "").split(os.pathsep):
            if raw_path:
                search_dirs.append(Path(raw_path))
    return tuple(dict.fromkeys(search_dirs))
