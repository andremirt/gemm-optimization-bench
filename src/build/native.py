from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path


def build_key(
    *,
    repo_root: Path,
    source_paths: tuple[Path, ...],
    compiler: str,
    compiler_version: str,
    compile_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
) -> str:
    digest = hashlib.sha256()
    digest.update(compiler.encode())
    digest.update(b"\0")
    digest.update(compiler_version.encode())
    digest.update(b"\0")
    for flag_group in (compile_flags, link_flags, dependency_cflags, dependency_libs):
        for flag in flag_group:
            digest.update(flag.encode())
            digest.update(b"\0")
    for source_path in source_paths:
        digest.update(str(source_path.relative_to(repo_root)).encode())
        digest.update(b"\0")
        digest.update(source_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def resolve_program(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"Required build program `{name}` was not found in PATH.")
    return path


def run_text(command: list[str], *, required: bool = True) -> str:
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if required and result.returncode != 0:
        stderr = result.stderr.strip()
        stdout = result.stdout.strip()
        details = "\n".join(part for part in (stderr, stdout) if part)
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: "
            f"{' '.join(command)}"
            + (f"\n{details}" if details else "")
        )
    return result.stdout


def join_flags(flags: tuple[str, ...]) -> str:
    return " ".join(ninja_escape(flag) for flag in flags)


def ninja_escape(value) -> str:
    return str(value).replace("$", "$$").replace(" ", "$ ")


def clean_stale_builds(build_root: Path, active_dirs: set[Path]) -> None:
    for active_dir in active_dirs:
        root = active_dir.parent
        if not root.exists():
            continue
        for child in root.iterdir():
            if child.is_dir() and child not in active_dirs:
                shutil.rmtree(child)

