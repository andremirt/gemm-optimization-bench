from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np


RUN_ROOT = Path(__file__).resolve().parents[2] / ".build" / "runs"


def create_run_dir() -> Path:
    run_dir = RUN_ROOT / uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def cleanup_run_dir(run_dir: Path | None) -> None:
    if run_dir is not None and run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)


def artifact_paths(run_dir: Path) -> dict[str, Path]:
    return {
        "a": run_dir / "a.npy",
        "b": run_dir / "b.npy",
        "reference": run_dir / "reference.npy",
    }


def write_inputs(run_dir: Path, m: int, k: int, n: int, dtype_name: str) -> None:
    dtype = np.dtype(dtype_name)
    rng = np.random.default_rng()
    a = rng.random((m, k), dtype=dtype)
    b = rng.random((k, n), dtype=dtype)
    paths = artifact_paths(run_dir)
    np.save(paths["a"], a)
    np.save(paths["b"], b)


def load_inputs(run_dir: Path, *, mmap_mode: str | None = "r"):
    paths = artifact_paths(run_dir)
    a = np.load(paths["a"], mmap_mode=mmap_mode)
    b = np.load(paths["b"], mmap_mode=mmap_mode)
    return a, b


def load_reference(run_dir: Path, *, mmap_mode: str | None = "r"):
    return np.load(artifact_paths(run_dir)["reference"], mmap_mode=mmap_mode)


def write_reference(run_dir: Path) -> None:
    a, b = load_inputs(run_dir, mmap_mode="r")
    reference = np.matmul(a, b)
    np.save(artifact_paths(run_dir)["reference"], reference)
