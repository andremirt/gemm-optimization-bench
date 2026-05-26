from __future__ import annotations

import json
import os
from pathlib import Path
import re

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
ASM_OUTPUT_DIR = REPO_ROOT / "scripts" / "asm_output"
NUMBA_CACHE_DIR = ASM_OUTPUT_DIR / "numba_cache"
SUMMARY_PATH = ASM_OUTPUT_DIR / "summary.json"
SOURCE_PATHS = (
    REPO_ROOT / "src" / "methods" / "python" / "numba_naive.py",
    REPO_ROOT / "src" / "methods" / "python" / "numba_optimized.py",
    Path(__file__).resolve(),
)

os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE_DIR))

VFMADD_RE = re.compile(r"\bvfmadd[0-9]*[a-z]*\b", re.IGNORECASE)
YMM_RE = re.compile(r"\bymm[0-9]+\b", re.IGNORECASE)
XMM_RE = re.compile(r"\bxmm[0-9]+\b", re.IGNORECASE)
ZMM_RE = re.compile(r"\bzmm[0-9]+\b", re.IGNORECASE)
GATHER_RE = re.compile(r"\bvgather[a-z0-9]*\b", re.IGNORECASE)
STACK_REF_RE = re.compile(r"[-0-9]*\(%rsp\)", re.IGNORECASE)
LOAD_RE = re.compile(r"\bvmov(?:sd|upd|apd|dqu|q)\b", re.IGNORECASE)
ADDRESS_RE = re.compile(
    r"\b(?:lea|add|sub|imul|shl|sar|vpadd|vpsll)[a-z]*\b",
    re.IGNORECASE,
)


def ensure_numba_assembly_report_current() -> None:
    if _assembly_report_is_current():
        return
    inspect_numba_assembly()


def inspect_numba_assembly() -> tuple[list[str], list[Path]]:
    ASM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NUMBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    reports = []
    summary_records = []
    written_paths = []
    for name, fn, args in _inspection_targets():
        summary, asm, hot_window, summary_record = _compile_and_inspect(
            name,
            fn,
            args,
        )
        output_path = ASM_OUTPUT_DIR / f"{name.removeprefix('_')}.s"
        hot_loop_path = ASM_OUTPUT_DIR / f"{name.removeprefix('_')}_hot_loop.txt"
        output_path.write_text(asm)
        hot_loop_path.write_text(hot_window)
        summary_record["asm_path"] = str(output_path.relative_to(REPO_ROOT))
        summary_record["hot_loop_path"] = str(hot_loop_path.relative_to(REPO_ROOT))
        written_paths.extend((output_path, hot_loop_path))
        reports.append(summary)
        summary_records.append(summary_record)

    SUMMARY_PATH.write_text(json.dumps(summary_records, indent=2))
    written_paths.append(SUMMARY_PATH)
    return reports, written_paths


def _assembly_report_is_current() -> bool:
    if not SUMMARY_PATH.exists():
        return False
    summary_mtime = SUMMARY_PATH.stat().st_mtime
    if any(
        source_path.exists() and source_path.stat().st_mtime > summary_mtime
        for source_path in SOURCE_PATHS
    ):
        return False
    try:
        summary_records = json.loads(SUMMARY_PATH.read_text())
    except json.JSONDecodeError:
        return False
    for record in summary_records:
        asm_path = REPO_ROOT / str(record.get("asm_path", ""))
        hot_loop_path = REPO_ROOT / str(record.get("hot_loop_path", ""))
        if not asm_path.exists() or not hot_loop_path.exists():
            return False
    return True


def _inspection_targets():
    from src.methods.python.numba_naive import _numba_naive_kernel
    from src.methods.python.numba_optimized import (
        _kernel_f32_e_only,
        _kernel_f32_mixed,
        _kernel_f32_p_nosmt,
        _kernel_f64_e_only,
        _kernel_f64_mixed,
        _kernel_f64_p_nosmt,
        _microkernel_2x4_f64,
        _microkernel_4x4_f32,
        _microkernel_4x4_f64,
        _microkernel_4x8_f32,
    )

    a_f32 = np.zeros((8, 8), dtype=np.float32)
    b_f32 = np.zeros((8, 8), dtype=np.float32)
    c_f32 = np.zeros((8, 8), dtype=np.float32)

    a_f64 = np.zeros((8, 8), dtype=np.float64)
    b_f64 = np.zeros((8, 8), dtype=np.float64)
    c_f64 = np.zeros((8, 8), dtype=np.float64)

    return (
        ("_numba_naive_kernel_f32", _numba_naive_kernel, (a_f32, b_f32, c_f32)),
        ("_numba_naive_kernel_f64", _numba_naive_kernel, (a_f64, b_f64, c_f64)),
        (
            "_microkernel_4x8_f32",
            _microkernel_4x8_f32,
            (a_f32, b_f32, c_f32, 0, 0, 8, 0, 0),
        ),
        (
            "_microkernel_4x4_f32",
            _microkernel_4x4_f32,
            (a_f32, b_f32, c_f32, 0, 0, 8, 0, 0),
        ),
        (
            "_microkernel_4x4_f64",
            _microkernel_4x4_f64,
            (a_f64, b_f64, c_f64, 0, 0, 8, 0, 0),
        ),
        (
            "_microkernel_2x4_f64",
            _microkernel_2x4_f64,
            (a_f64, b_f64, c_f64, 0, 0, 8, 0, 0),
        ),
        ("_kernel_f32_p_nosmt", _kernel_f32_p_nosmt, (a_f32, b_f32, c_f32)),
        ("_kernel_f32_e_only", _kernel_f32_e_only, (a_f32, b_f32, c_f32)),
        ("_kernel_f32_mixed", _kernel_f32_mixed, (a_f32, b_f32, c_f32)),
        ("_kernel_f64_p_nosmt", _kernel_f64_p_nosmt, (a_f64, b_f64, c_f64)),
        ("_kernel_f64_e_only", _kernel_f64_e_only, (a_f64, b_f64, c_f64)),
        ("_kernel_f64_mixed", _kernel_f64_mixed, (a_f64, b_f64, c_f64)),
    )


def _hot_fma_window(asm: str, context_lines: int = 16) -> list[str]:
    lines = asm.splitlines()
    fma_indices = [
        index
        for index, line in enumerate(lines)
        if VFMADD_RE.search(line)
    ]
    if not fma_indices:
        return []

    best_start = 0
    best_score = -1
    window_size = context_lines * 2 + 1
    for fma_index in fma_indices:
        start = max(0, fma_index - context_lines)
        end = min(len(lines), start + window_size)
        window = lines[start:end]
        score = sum(1 for line in window if VFMADD_RE.search(line))
        if score > best_score:
            best_start = start
            best_score = score

    best_end = min(len(lines), best_start + window_size)
    return lines[best_start:best_end]


def _count_matches(pattern: re.Pattern, lines: list[str]) -> int:
    return sum(len(pattern.findall(line)) for line in lines)


def _asm_summary(name: str, asm: str) -> tuple[str, str, dict[str, object]]:
    vfmadd_matches = VFMADD_RE.findall(asm)
    ymm_matches = YMM_RE.findall(asm)
    xmm_matches = XMM_RE.findall(asm)
    zmm_matches = ZMM_RE.findall(asm)
    gather_matches = GATHER_RE.findall(asm)
    stack_matches = STACK_REF_RE.findall(asm)

    hot_window = _hot_fma_window(asm)
    hot_window_text = "\n".join(hot_window)
    hot_window_summary = [
        f"  hot_window_vfmadd_count: {_count_matches(VFMADD_RE, hot_window)}",
        f"  hot_window_gather_count: {_count_matches(GATHER_RE, hot_window)}",
        f"  hot_window_stack_ref_count: {_count_matches(STACK_REF_RE, hot_window)}",
        f"  hot_window_load_count: {_count_matches(LOAD_RE, hot_window)}",
        f"  hot_window_address_op_count: {_count_matches(ADDRESS_RE, hot_window)}",
    ]

    first_fma_lines = [
        line.strip()
        for line in asm.splitlines()
        if "vfmadd" in line.lower()
    ][:3]
    summary_record = {
        "name": name,
        "vfmadd_found": bool(vfmadd_matches),
        "vfmadd_count": len(vfmadd_matches),
        "ymm_used": bool(ymm_matches),
        "xmm_used": bool(xmm_matches),
        "zmm_used": bool(zmm_matches),
        "gather_count": len(gather_matches),
        "stack_ref_count": len(stack_matches),
        "hot_window_vfmadd_count": _count_matches(VFMADD_RE, hot_window),
        "hot_window_gather_count": _count_matches(GATHER_RE, hot_window),
        "hot_window_stack_ref_count": _count_matches(STACK_REF_RE, hot_window),
        "hot_window_load_count": _count_matches(LOAD_RE, hot_window),
        "hot_window_address_op_count": _count_matches(ADDRESS_RE, hot_window),
        "sample_fma_lines": first_fma_lines,
    }

    summary = "\n".join(
        [
            f"[{name}]",
            f"  vfmadd_found: {'yes' if vfmadd_matches else 'no'}",
            f"  vfmadd_count: {len(vfmadd_matches)}",
            f"  ymm_used: {'yes' if ymm_matches else 'no'}",
            f"  xmm_used: {'yes' if xmm_matches else 'no'}",
            f"  zmm_used: {'yes' if zmm_matches else 'no'}",
            f"  gather_count: {len(gather_matches)}",
            f"  stack_ref_count: {len(stack_matches)}",
            *hot_window_summary,
            "  sample_fma_lines:",
            *(
                [f"    {line}" for line in first_fma_lines]
                if first_fma_lines
                else ["    <none>"]
            ),
        ]
    )
    return summary, hot_window_text, summary_record


def _compile_and_inspect(
    name: str,
    fn,
    args: tuple,
) -> tuple[str, str, str, dict[str, object]]:
    fn(*args)
    signature = fn.signatures[-1]
    asm = fn.inspect_asm(signature)
    summary, hot_window, summary_record = _asm_summary(name, asm)
    return summary, asm, hot_window, summary_record
