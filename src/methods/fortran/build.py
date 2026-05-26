from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = Path(__file__).resolve().parent
BUILD_ROOT = REPO_ROOT / ".build" / "fortran"
ASM_REPORT_ROOT = BUILD_ROOT / "asm_reports"

VFMADD_RE = re.compile(r"\bvfmadd\d*[a-z]*\b", re.IGNORECASE)
GATHER_RE = re.compile(r"\bvgather[a-z\d]*\b", re.IGNORECASE)
STACK_REF_RE = re.compile(
    r"(?:\[[^\]]*(?:rsp|esp|rbp|ebp)[^\]]*\]|[-+0-9a-fx]*\(%[re]?[sb]p\))",
    re.IGNORECASE,
)
LOAD_RE = re.compile(
    r"\b(?:vmov(?:sd|ss|upd|ups|apd|aps|dqu|dqu8|dqu16|dqu32|dqu64|q)|mov(?:sd|ss|apd|aps|ups|upd))\b",
    re.IGNORECASE,
)
ADDRESS_RE = re.compile(
    r"\b(?:lea|add|sub|imul|shl|shr|sar|sal|inc|dec|vpadd|vpsll|vpsrl)[a-z\d]*\b",
    re.IGNORECASE,
)

ASM_SYMBOL_TARGETS = (
    {
        "method_kind": "naive",
        "symbol": "gemm_naive_f32",
        "symbol_level": "method",
        "dtype": "float32",
        "profiles": ("n/a",),
    },
    {
        "method_kind": "naive",
        "symbol": "gemm_naive_f64",
        "symbol_level": "method",
        "dtype": "float64",
        "profiles": ("n/a",),
    },
    {
        "method_kind": "optimized",
        "symbol": "run_f32_8x8",
        "symbol_level": "run",
        "dtype": "float32",
        "profiles": ("p-nosmt", "p-smt", "e"),
    },
    {
        "method_kind": "optimized",
        "symbol": "run_f32_8x8_dynamic",
        "symbol_level": "run",
        "dtype": "float32",
        "profiles": ("p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
    {
        "method_kind": "optimized",
        "symbol": "run_f64_4x8",
        "symbol_level": "run",
        "dtype": "float64",
        "profiles": ("p-nosmt", "p-smt", "e"),
    },
    {
        "method_kind": "optimized",
        "symbol": "run_f64_4x8_dynamic",
        "symbol_level": "run",
        "dtype": "float64",
        "profiles": ("p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
    {
        "method_kind": "optimized",
        "symbol": "micro_f32_8x8",
        "symbol_level": "microkernel",
        "dtype": "float32",
        "profiles": ("p-nosmt", "p-smt", "e", "p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
    {
        "method_kind": "optimized",
        "symbol": "micro_f64_4x8",
        "symbol_level": "microkernel",
        "dtype": "float64",
        "profiles": ("p-nosmt", "p-smt", "e", "p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
    {
        "method_kind": "experimental",
        "symbol": "run_f32_8x8",
        "symbol_level": "run",
        "dtype": "float32",
        "profiles": ("p-nosmt", "p-smt", "e"),
    },
    {
        "method_kind": "experimental",
        "symbol": "run_f32_8x8_dynamic",
        "symbol_level": "run",
        "dtype": "float32",
        "profiles": ("p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
    {
        "method_kind": "experimental",
        "symbol": "micro_f32_8x8",
        "symbol_level": "microkernel",
        "dtype": "float32",
        "profiles": ("p-nosmt", "p-smt", "e", "p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
    {
        "method_kind": "experimental",
        "symbol": "run_f64_4x8",
        "symbol_level": "run",
        "dtype": "float64",
        "profiles": ("p-nosmt", "p-smt", "e"),
    },
    {
        "method_kind": "experimental",
        "symbol": "run_f64_4x8_dynamic",
        "symbol_level": "run",
        "dtype": "float64",
        "profiles": ("p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
    {
        "method_kind": "experimental",
        "symbol": "micro_f64_4x8",
        "symbol_level": "microkernel",
        "dtype": "float64",
        "profiles": ("p-nosmt", "p-smt", "e", "p-nosmt_e_mixed", "p-smt_e_mixed"),
    },
)

OPTIMIZED_PROFILE_SUBROUTINES = {
    ("float32", "p-nosmt"): {
        "gemm_optimized_f32_p_nosmt",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-smt"): {
        "gemm_optimized_f32_p_smt",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "e"): {
        "gemm_optimized_f32_e",
        "run_f32_8x8",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-nosmt_e_mixed"): {
        "gemm_optimized_f32_p_nosmt_e_mixed",
        "run_f32_8x8_dynamic",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float32", "p-smt_e_mixed"): {
        "gemm_optimized_f32_p_smt_e_mixed",
        "run_f32_8x8_dynamic",
        "pack_a_f32",
        "pack_b_f32",
        "micro_f32_8x8",
        "scalar_tile_f32",
    },
    ("float64", "p-nosmt"): {
        "gemm_optimized_f64_p_nosmt",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-smt"): {
        "gemm_optimized_f64_p_smt",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "e"): {
        "gemm_optimized_f64_e",
        "run_f64_4x8",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-nosmt_e_mixed"): {
        "gemm_optimized_f64_p_nosmt_e_mixed",
        "run_f64_4x8_dynamic",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
    ("float64", "p-smt_e_mixed"): {
        "gemm_optimized_f64_p_smt_e_mixed",
        "run_f64_4x8_dynamic",
        "pack_a_f64",
        "pack_b_f64",
        "micro_f64_4x8",
        "scalar_tile_f64",
    },
}


def build_openblas_gfortran() -> Path:
    from src.methods.fortran_composer import FORTRAN_KERNEL_SPECS

    return build_fortran_kernel(FORTRAN_KERNEL_SPECS["fortran_openblas"])


def build_mkl_gfortran() -> Path:
    from src.methods.fortran_composer import FORTRAN_KERNEL_SPECS

    return build_fortran_kernel(FORTRAN_KERNEL_SPECS["fortran_mkl"])


def build_fortran_kernel(spec) -> Path:
    (
        source_paths,
        compiler,
        compiler_version,
        dependency_cflags,
        dependency_libs,
    ) = _resolve_build_inputs(spec)
    report_flags = _vector_report_flags(spec.compiler)
    return _build_shared_library(
        source_paths=source_paths,
        build_name=spec.build_name,
        library_name=spec.library_name,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=tuple(spec.compile_flags),
        report_flags=tuple(report_flags),
        link_flags=tuple(spec.link_flags),
        dependency_cflags=tuple(dependency_cflags),
        dependency_libs=tuple(dependency_libs),
    )


def clean_stale_builds(specs) -> None:
    active_dirs = {_build_dir_for_spec(spec) for spec in specs}
    for active_dir in active_dirs:
        build_root = active_dir.parent
        if not build_root.exists():
            continue
        for child in build_root.iterdir():
            if child.is_dir() and child not in active_dirs:
                shutil.rmtree(child)


def _build_dir_for_spec(spec) -> Path:
    (
        source_paths,
        compiler,
        compiler_version,
        dependency_cflags,
        dependency_libs,
    ) = _resolve_build_inputs(spec)
    report_flags = _vector_report_flags(spec.compiler)
    build_key = _build_key(
        source_paths=source_paths,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=(*tuple(spec.compile_flags), *tuple(report_flags)),
        link_flags=tuple(spec.link_flags),
        dependency_cflags=tuple(dependency_cflags),
        dependency_libs=tuple(dependency_libs),
    )
    return BUILD_ROOT / spec.build_name / build_key


def _resolve_build_inputs(spec):
    source_paths = tuple(SOURCE_DIR / source_name for source_name in spec.source_names)
    compiler = _resolve_program(spec.compiler)
    compiler_version = _run_text([compiler, "--version"]).splitlines()[0]
    dependency_cflags, dependency_libs = _dependency_flags(spec.dependency)
    return source_paths, compiler, compiler_version, dependency_cflags, dependency_libs


def _dependency_flags(dependency: str | None) -> tuple[list[str], list[str]]:
    if dependency is None:
        return [], []
    if dependency == "openblas":
        pkg_config = _resolve_program("pkg-config")
        cflags = _split_flags(
            _run_text([pkg_config, "--cflags", "openblas"], required=False)
        )
        libs = _split_flags(_run_text([pkg_config, "--libs", "openblas"]))
        return cflags, libs
    if dependency == "mkl":
        return _mkl_dynamic_flags()
    raise ValueError(f"Unsupported Fortran dependency `{dependency}`.")


def _build_shared_library(
    *,
    source_paths: tuple[Path, ...],
    build_name: str,
    library_name: str,
    compiler: str,
    compiler_version: str,
    compile_flags: tuple[str, ...],
    report_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
) -> Path:
    ninja = _resolve_program("ninja")
    build_key = _build_key(
        source_paths=source_paths,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=(*compile_flags, *report_flags),
        link_flags=link_flags,
        dependency_cflags=dependency_cflags,
        dependency_libs=dependency_libs,
    )
    build_dir = BUILD_ROOT / build_name / build_key
    library_path = build_dir / library_name
    ninja_path = build_dir / "build.ninja"

    build_dir.mkdir(parents=True, exist_ok=True)
    ninja_text = _render_ninja(
        source_paths=source_paths,
        compiler=compiler,
        compile_flags=compile_flags,
        report_flags=report_flags,
        link_flags=link_flags,
        dependency_cflags=dependency_cflags,
        dependency_libs=dependency_libs,
        library_path=library_path,
    )
    if not ninja_path.exists() or ninja_path.read_text() != ninja_text:
        ninja_path.write_text(ninja_text)

    try:
        _run_text([ninja, "-C", str(build_dir), str(library_path)])
    except RuntimeError as exc:
        build_failure_details = _build_failure_details(build_dir)
        if build_failure_details:
            raise RuntimeError(f"{exc}\n\n{build_failure_details}") from exc
        raise
    vector_report_record = _write_vector_report_summary(
        source_paths=source_paths,
        build_name=build_name,
        library_path=library_path,
        compiler=compiler,
        compiler_version=compiler_version,
        compile_flags=compile_flags,
        report_flags=report_flags,
        link_flags=link_flags,
        dependency_cflags=dependency_cflags,
        dependency_libs=dependency_libs,
    )
    _write_assembly_report_summary(vector_report_record)
    return library_path


def _mkl_dynamic_flags() -> tuple[list[str], list[str]]:
    mklroot = os.environ.get("MKLROOT")
    if not mklroot:
        raise RuntimeError(
            "MKLROOT is not set. Source Intel oneAPI setvars.sh or use the "
            "Intel target for the Docker image before selecting an Intel MKL method."
        )

    mklroot_path = Path(mklroot)
    include_dir = mklroot_path / "include"
    candidate_lib_dirs = (
        mklroot_path / "lib",
        mklroot_path / "lib" / "intel64",
    )
    lib_dirs = [lib_dir for lib_dir in candidate_lib_dirs if lib_dir.exists()]
    if not lib_dirs:
        raise RuntimeError(
            f"No MKL library directory found below MKLROOT `{mklroot_path}`."
        )

    cflags = [f"-I{include_dir}"] if include_dir.exists() else []
    libs = []
    for lib_dir in lib_dirs:
        libs.extend((f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"))
    libs.append("-lmkl_rt")
    return cflags, libs


def _build_key(
    *,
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
        digest.update(str(source_path.relative_to(REPO_ROOT)).encode())
        digest.update(b"\0")
        digest.update(source_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _render_ninja(
    *,
    source_paths: tuple[Path, ...],
    compiler: str,
    compile_flags: tuple[str, ...],
    report_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
    library_path: Path,
) -> str:
    object_paths = [
        library_path.parent / f"{source_path.stem}.o" for source_path in source_paths
    ]
    lines = [
        f"fc = {_ninja_escape(compiler)}",
        "fflags = "
        + _join_flags((*compile_flags, *report_flags, *dependency_cflags)),
        "ldflags = " + _join_flags((*link_flags, *dependency_libs)),
        "",
        "rule fc",
        "  command = $fc $fflags -c $in -o $out > $out.compile.stdout 2> $out.compile.stderr",
        "  description = FC $out",
        "",
        "rule link",
        "  command = $fc $in $ldflags -o $out > $out.link.stdout 2> $out.link.stderr",
        "  description = LINK $out",
        "",
    ]
    for source_path, object_path in zip(source_paths, object_paths, strict=True):
        lines.append(
            f"build {_ninja_escape(object_path)}: fc {_ninja_escape(source_path)}"
        )
    lines.extend(
        [
            "",
            "build "
            + _ninja_escape(library_path)
            + ": link "
            + " ".join(_ninja_escape(object_path) for object_path in object_paths),
            "",
            "default " + _ninja_escape(library_path),
            "",
        ]
    )
    return "\n".join(lines)


def _vector_report_flags(compiler_name: str) -> list[str]:
    normalized_compiler_name = Path(compiler_name).name.lower()
    if normalized_compiler_name.startswith("gfortran"):
        return ["-fopt-info-vec-optimized", "-fopt-info-vec-missed"]
    if normalized_compiler_name.startswith("flang"):
        return [
            "-Rpass=loop-vectorize",
            "-Rpass-missed=loop-vectorize",
            "-Rpass-analysis=loop-vectorize",
        ]
    if normalized_compiler_name == "ifx":
        return ["-qopt-report=5", "-qopt-report-phase=vec"]
    return []


def _write_vector_report_summary(
    *,
    source_paths: tuple[Path, ...],
    build_name: str,
    library_path: Path,
    compiler: str,
    compiler_version: str,
    compile_flags: tuple[str, ...],
    report_flags: tuple[str, ...],
    link_flags: tuple[str, ...],
    dependency_cflags: tuple[str, ...],
    dependency_libs: tuple[str, ...],
) -> dict[str, object]:
    build_dir = library_path.parent
    report_text_parts = []
    for pattern in ("*.compile.stderr", "*.compile.stdout", "*.optrpt"):
        for report_path in sorted(build_dir.glob(pattern)):
            report_text = report_path.read_text(errors="replace")
            if report_text.strip():
                report_text_parts.extend((f"[{report_path.name}]", report_text))
    report_text = "\n".join(report_text_parts)
    report_path = build_dir / "fortran_vector_report.txt"
    report_path.write_text(report_text)

    record = {
        "build_name": build_name,
        "library_path": str(library_path.relative_to(REPO_ROOT)),
        "source": ", ".join(
            str(source_path.relative_to(REPO_ROOT)) for source_path in source_paths
        ),
        "compiler": Path(compiler).name,
        "compiler_path": compiler,
        "compiler_version": compiler_version,
        "compile_flags": " ".join(compile_flags),
        "report_flags": " ".join(report_flags),
        "link_flags": " ".join(link_flags),
        "dependency_cflags": " ".join(dependency_cflags),
        "dependency_libs": " ".join(dependency_libs),
        "vectorized_loop_count": _vectorized_loop_count(report_text),
        "missed_loop_count": _missed_loop_count(report_text),
        "report_path": str(report_path.relative_to(REPO_ROOT)),
    }
    profile_reports = _profile_vector_reports(
        report_text,
        source_paths,
    )
    if profile_reports:
        record["profile_reports"] = profile_reports
    subroutine_reports = _subroutine_vector_reports(
        report_text,
        source_paths,
    )
    if subroutine_reports:
        record["subroutine_reports"] = subroutine_reports

    summary_dir = BUILD_ROOT / "vector_reports"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "summary.json"
    if summary_path.exists():
        records = json.loads(summary_path.read_text())
    else:
        records = []

    records_by_library = {
        existing_record["library_path"]: existing_record
        for existing_record in records
        if "library_path" in existing_record
    }
    records_by_library[record["library_path"]] = record
    summary_path.write_text(
        json.dumps(
            sorted(
                records_by_library.values(),
                key=lambda existing_record: existing_record["library_path"],
            ),
            indent=2,
        )
    )
    return record


def _build_failure_details(build_dir: Path) -> str:
    link_detail_parts = _build_log_details(
        build_dir,
        ("*.link.stderr", "*.link.stdout"),
    )
    detail_parts = link_detail_parts or _build_log_details(
        build_dir,
        ("*.compile.stderr", "*.compile.stdout"),
    )
    if not detail_parts:
        return ""
    details = "\n\n".join(detail_parts)
    if len(details) > 4000:
        details = details[:4000] + "\n..."
    return details


def _build_log_details(build_dir: Path, patterns: tuple[str, ...]) -> list[str]:
    detail_parts = []
    for pattern in patterns:
        for report_path in sorted(build_dir.glob(pattern)):
            report_text = report_path.read_text(errors="replace").strip()
            if report_text:
                detail_parts.append(f"{report_path.name}:\n{report_text}")
    return detail_parts


def inspect_fortran_assembly_records(
    vector_records: list[dict[str, object]],
    *,
    build_name: str | None = None,
    library_path: str | None = None,
    latest: bool = False,
) -> list[dict[str, object]]:
    records = _filter_asm_vector_records(
        vector_records,
        build_name=build_name,
        library_path=library_path,
        latest=latest,
    )
    asm_records = []
    for record in records:
        asm_records.extend(_inspect_assembly_record(record))
    return asm_records


def write_fortran_assembly_summary(
    asm_records: list[dict[str, object]],
    *,
    replace_libraries: set[str] | None = None,
) -> Path:
    ASM_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = ASM_REPORT_ROOT / "summary.json"
    if summary_path.exists():
        existing_records = json.loads(summary_path.read_text())
    else:
        existing_records = []

    if replace_libraries is None:
        replace_libraries = {
            str(record.get("library_path", ""))
            for record in asm_records
            if record.get("library_path")
        }
    retained_records = [
        record
        for record in existing_records
        if str(record.get("library_path", "")) not in replace_libraries
    ]
    summary_records = [*retained_records, *asm_records]
    summary_path.write_text(
        json.dumps(
            sorted(
                summary_records,
                key=lambda row: (
                    str(row.get("library_path", "")),
                    str(row.get("dtype", "")),
                    str(row.get("fortran_profile", "")),
                    str(row.get("symbol_level", "")),
                    str(row.get("symbol", "")),
                ),
            ),
            indent=2,
        )
    )
    return summary_path


def _write_assembly_report_summary(vector_report_record: dict[str, object]) -> None:
    library_path = str(vector_report_record.get("library_path", ""))
    if not library_path:
        return
    ASM_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    asm_records = inspect_fortran_assembly_records(
        [vector_report_record],
        library_path=library_path,
    )
    write_fortran_assembly_summary(
        asm_records,
        replace_libraries={library_path},
    )


def _filter_asm_vector_records(
    records: list[dict[str, object]],
    *,
    build_name: str | None,
    library_path: str | None,
    latest: bool,
) -> list[dict[str, object]]:
    filtered = [
        record
        for record in records
        if (
            _method_kind(str(record.get("build_name", "")))
            in {"naive", "optimized", "experimental"}
        )
    ]
    if build_name is not None:
        filtered = [
            record for record in filtered if record.get("build_name") == build_name
        ]
    if library_path is not None:
        filtered = [
            record for record in filtered if record.get("library_path") == library_path
        ]
    if latest and filtered:
        return [max(filtered, key=_report_mtime)]
    return filtered


def _method_kind(build_name: str) -> str | None:
    if build_name.startswith("naive-"):
        return "naive"
    if build_name.startswith("optimized-"):
        return "optimized"
    if build_name.startswith("experimental-"):
        return "experimental"
    return None


def _report_mtime(record: dict[str, object]) -> float:
    report_path = REPO_ROOT / str(record.get("report_path", ""))
    return report_path.stat().st_mtime if report_path.exists() else -1.0


def _inspect_assembly_record(record: dict[str, object]) -> list[dict[str, object]]:
    library_path = REPO_ROOT / str(record["library_path"])
    if not library_path.exists():
        return []

    build_name = str(record.get("build_name", ""))
    method_kind = _method_kind(build_name)
    if method_kind is None:
        return []

    build_key = library_path.parent.name
    symbols = _symbol_table(library_path)
    records = []
    for target in ASM_SYMBOL_TARGETS:
        if target["method_kind"] != method_kind:
            continue
        resolved_symbol = _resolve_symbol(symbols, target)
        for profile in target["profiles"]:
            output_stem = _safe_asm_name(
                f"{build_name}-{build_key}-{target['symbol']}-{profile}"
            )
            asm_path = ASM_REPORT_ROOT / f"{output_stem}.s"
            hot_loop_path = ASM_REPORT_ROOT / f"{output_stem}_hot_loop.txt"
            row = {
                "build_name": build_name,
                "library_path": str(record["library_path"]),
                "compiler": record.get("compiler", ""),
                "compiler_version": record.get("compiler_version", ""),
                "compile_flags": record.get("compile_flags", ""),
                "dtype": target["dtype"],
                "fortran_profile": profile,
                "symbol_level": target["symbol_level"],
                "symbol": target["symbol"],
                "resolved_symbol": resolved_symbol or "",
                "asm_path": "symbol not found",
                "hot_loop_path": "",
            }
            if resolved_symbol is not None:
                asm = _disassemble_symbol(library_path, resolved_symbol)
                summary = _assembly_summary(asm)
                asm_path.write_text(asm)
                hot_loop_path.write_text(str(summary.pop("hot_window")))
                row.update(summary)
                row["asm_path"] = str(asm_path.relative_to(REPO_ROOT))
                row["hot_loop_path"] = str(hot_loop_path.relative_to(REPO_ROOT))
            records.append(row)
    return records


def _symbol_table(binary_path: Path) -> list[dict[str, object]]:
    symbol_text = _run_text(["objdump", "-t", str(binary_path)])
    symbols = []
    for line in symbol_text.splitlines():
        parts = line.split()
        if len(parts) < 6 or ".text" not in parts:
            continue
        text_index = parts.index(".text")
        if text_index + 2 >= len(parts):
            continue
        try:
            size = int(parts[text_index + 1], 16)
        except ValueError:
            size = 0
        symbols.append({"name": parts[text_index + 2], "size": size})
    return symbols


def _resolve_symbol(symbols: list[dict[str, object]], target: dict) -> str | None:
    target_name = str(target["symbol"]).lower()
    candidates = [
        symbol
        for symbol in symbols
        if target_name in str(symbol["name"]).lower()
    ]
    if not candidates:
        return None

    def score(symbol: dict[str, object]) -> tuple[int, int, int]:
        symbol_name = str(symbol["name"]).lower()
        is_openmp_body = int(
            target["symbol_level"] == "run"
            and (
                "omp" in symbol_name
                or "parallel" in symbol_name
                or "dir.omp" in symbol_name
            )
        )
        is_exact_public = int(
            symbol_name.endswith(target_name)
            or symbol_name.endswith(f"{target_name}_")
        )
        return (is_openmp_body, is_exact_public, int(symbol["size"]))

    return str(max(candidates, key=score)["name"])


def _disassemble_symbol(binary_path: Path, symbol_name: str) -> str:
    try:
        return _run_text(
            [
                "objdump",
                "-d",
                "-Mintel",
                f"--disassemble={symbol_name}",
                str(binary_path),
            ]
        )
    except RuntimeError:
        full_asm = _run_text(["objdump", "-d", "-Mintel", str(binary_path)])
        return _extract_symbol_from_full_asm(full_asm, symbol_name)


def _extract_symbol_from_full_asm(full_asm: str, symbol_name: str) -> str:
    lines = full_asm.splitlines()
    header_re = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:$")
    start = None
    for index, line in enumerate(lines):
        match = header_re.match(line.strip())
        if match and match.group(1) == symbol_name:
            start = index
            break
    if start is None:
        return ""
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if header_re.match(lines[index].strip()):
            end = index
            break
    return "\n".join(lines[start:end])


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
    return lines[best_start : min(len(lines), best_start + window_size)]


def _count_matches(pattern: re.Pattern, lines: list[str]) -> int:
    return sum(len(pattern.findall(line)) for line in lines)


def _assembly_summary(asm: str) -> dict[str, object]:
    lines = asm.splitlines()
    hot_window = _hot_fma_window(asm)
    return {
        "vfmadd_count": _count_matches(VFMADD_RE, lines),
        "gather_count": _count_matches(GATHER_RE, lines),
        "stack_ref_count": _count_matches(STACK_REF_RE, lines),
        "hot_window_vfmadd_count": _count_matches(VFMADD_RE, hot_window),
        "hot_window_gather_count": _count_matches(GATHER_RE, hot_window),
        "hot_window_stack_ref_count": _count_matches(STACK_REF_RE, hot_window),
        "hot_window_load_count": _count_matches(LOAD_RE, hot_window),
        "hot_window_address_op_count": _count_matches(ADDRESS_RE, hot_window),
        "hot_window": "\n".join(hot_window),
    }


def _safe_asm_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)


def _vectorized_loop_count(report_text: str) -> int:
    return sum(
        1
        for line in report_text.splitlines()
        if re.search(r"\bvectorized\b", line, re.IGNORECASE)
        and not re.search(r"\bnot vectorized\b", line, re.IGNORECASE)
    )


def _missed_loop_count(report_text: str) -> int:
    return sum(
        1
        for line in report_text.splitlines()
        if re.search(r"\b(missed|not vectorized|remark #15475)\b", line, re.IGNORECASE)
    )


def _profile_vector_reports(
    report_text: str,
    source_paths: tuple[Path, ...],
) -> list[dict[str, object]]:
    optimized_source_paths = [
        source_path
        for source_path in source_paths
        if source_path.name in {"optimized.f90", "experimental.f90"}
    ]
    if not optimized_source_paths:
        return []

    source_path = optimized_source_paths[0]
    subroutine_ranges = _fortran_subroutine_ranges(source_path)
    if not subroutine_ranges:
        return []

    diagnostics = _vector_report_diagnostics(report_text)
    profile_reports = []
    profile_subroutines = OPTIMIZED_PROFILE_SUBROUTINES
    if source_path.name == "experimental.f90":
        profile_subroutines = {
            (dtype, profile): {
                subroutine.replace("gemm_optimized_", "gemm_experimental_")
                for subroutine in subroutines
            }
            for (dtype, profile), subroutines in OPTIMIZED_PROFILE_SUBROUTINES.items()
        }
    for (dtype, profile), subroutines in profile_subroutines.items():
        vectorized_count = 0
        missed_count = 0
        for diagnostic in diagnostics:
            subroutine = _subroutine_for_line(
                diagnostic["line"],
                subroutine_ranges,
            )
            if subroutine not in subroutines:
                continue
            if diagnostic["status"] == "vectorized":
                vectorized_count += 1
            elif diagnostic["status"] == "missed":
                missed_count += 1
        profile_reports.append(
            {
                "dtype": dtype,
                "fortran_profile": profile,
                "subroutines": ", ".join(sorted(subroutines)),
                "profile_vectorized_loop_count": vectorized_count,
                "profile_missed_loop_count": missed_count,
            }
        )
    return profile_reports


def _subroutine_vector_reports(
    report_text: str,
    source_paths: tuple[Path, ...],
) -> list[dict[str, object]]:
    if not source_paths:
        return []

    source_path = source_paths[0]
    subroutine_ranges = _fortran_subroutine_ranges(source_path)
    if not subroutine_ranges:
        return []

    diagnostics = _vector_report_diagnostics(report_text)
    reports = []
    for subroutine in sorted(subroutine_ranges):
        vectorized_count, missed_count = _subroutine_vector_loop_counts(
            subroutine,
            diagnostics,
            subroutine_ranges,
        )
        if vectorized_count == 0 and missed_count == 0:
            continue
        for metadata in _subroutine_report_metadata(source_path.name, subroutine):
            reports.append(
                {
                    **metadata,
                    "subroutine": subroutine,
                    "subroutine_vectorized_loop_count": vectorized_count,
                    "subroutine_missed_loop_count": missed_count,
                }
            )
    return reports


def _subroutine_vector_loop_counts(
    subroutine: str,
    diagnostics: list[dict[str, object]],
    subroutine_ranges: dict[str, tuple[int, int]],
) -> tuple[int, int]:
    vectorized_count = 0
    missed_count = 0
    for diagnostic in diagnostics:
        diagnostic_subroutine = _subroutine_for_line(
            diagnostic["line"],
            subroutine_ranges,
        )
        if diagnostic_subroutine != subroutine:
            continue
        if diagnostic["status"] == "vectorized":
            vectorized_count += 1
        elif diagnostic["status"] == "missed":
            missed_count += 1
    return vectorized_count, missed_count


def _subroutine_report_metadata(
    source_name: str,
    subroutine: str,
) -> list[dict[str, str]]:
    if source_name in {"optimized.f90", "experimental.f90"}:
        reports = []
        for dtype, profiles in _optimized_subroutine_profile_map(
            subroutine
        ).items():
            reports.append(
                {
                    "dtype": dtype,
                    "fortran_profiles": ", ".join(profiles),
                    "fortran_profile": ",".join(profiles),
                }
            )
        return reports or [
            {
                "dtype": _dtype_from_subroutine_name(subroutine),
                "fortran_profiles": "n/a",
                "fortran_profile": "n/a",
            }
        ]
    return [
        {
            "dtype": _dtype_from_subroutine_name(subroutine),
            "fortran_profiles": "n/a",
            "fortran_profile": "n/a",
        }
    ]


def _optimized_subroutine_profile_map(
    subroutine: str,
) -> dict[str, list[str]]:
    profile_map: dict[str, list[str]] = {}
    for (dtype, profile), subroutines in OPTIMIZED_PROFILE_SUBROUTINES.items():
        if subroutine in subroutines:
            profile_map.setdefault(dtype, []).append(profile)
    return {
        dtype: sorted(profiles)
        for dtype, profiles in profile_map.items()
    }


def _dtype_from_subroutine_name(subroutine: str) -> str:
    if "_f32" in subroutine or subroutine.endswith("f32"):
        return "float32"
    if "_f64" in subroutine or subroutine.endswith("f64"):
        return "float64"
    return "unknown"


def _fortran_subroutine_ranges(source_path: Path) -> dict[str, tuple[int, int]]:
    source_lines = source_path.read_text(errors="replace").splitlines()
    ranges: dict[str, tuple[int, int]] = {}
    current_name = None
    current_start = None
    for line_number, line in enumerate(source_lines, start=1):
        start_match = re.match(
            r"\s*subroutine\s+([a-z_][a-z\d_]*)\b",
            line,
            re.IGNORECASE,
        )
        if start_match:
            current_name = start_match.group(1).lower()
            current_start = line_number
            continue
        end_match = re.match(
            r"\s*end\s+subroutine(?:\s+([a-z_][a-z\d_]*))?\b",
            line,
            re.IGNORECASE,
        )
        if end_match and current_name is not None and current_start is not None:
            ranges[current_name] = (current_start, line_number)
            current_name = None
            current_start = None
    return ranges


def _vector_report_diagnostics(report_text: str) -> list[dict[str, object]]:
    diagnostics = []
    current_loop_line = None
    for report_line in report_text.splitlines():
        loop_line = _vector_report_loop_line_number(report_line)
        if loop_line is not None:
            current_loop_line = loop_line
        status = _vector_report_line_status(report_line)
        if status is None:
            continue
        line_number = _vector_report_line_number(report_line)
        if line_number is None:
            line_number = current_loop_line
        if line_number is None:
            continue
        diagnostics.append(
            {
                "line": line_number,
                "status": status,
            }
        )
    return diagnostics


def _vector_report_loop_line_number(report_line: str) -> int | None:
    loop_match = re.search(
        r"LOOP BEGIN at .*?\.f90\s*\(\s*(\d+)\s*,",
        report_line,
        re.IGNORECASE,
    )
    if loop_match:
        return int(loop_match.group(1))
    return None


def _vector_report_line_number(report_line: str) -> int | None:
    colon_match = re.search(r"\.f90:(\d+):\d+", report_line)
    if colon_match:
        return int(colon_match.group(1))
    paren_match = re.search(r"\.f90\s*\(\s*(\d+)\s*,", report_line)
    if paren_match:
        return int(paren_match.group(1))
    return None


def _vector_report_line_status(report_line: str) -> str | None:
    if re.search(r"\bnot vectorized\b|LOOP WAS NOT VECTORIZED|\bmissed\b", report_line, re.IGNORECASE):
        return "missed"
    if (
        re.search(r"\bvectorized\b|LOOP WAS VECTORIZED", report_line, re.IGNORECASE)
        and not re.search(r"\bnot vectorized\b", report_line, re.IGNORECASE)
    ):
        return "vectorized"
    return None


def _subroutine_for_line(
    line_number: object,
    subroutine_ranges: dict[str, tuple[int, int]],
) -> str | None:
    if not isinstance(line_number, int):
        return None
    for subroutine, (start_line, end_line) in subroutine_ranges.items():
        if start_line <= line_number <= end_line:
            return subroutine
    return None


def _resolve_program(name: str) -> str:
    program = shutil.which(name)
    if program is None:
        raise RuntimeError(f"Required build program `{name}` was not found in PATH.")
    return program


def _run_text(command: list[str], *, required: bool = True) -> str:
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        if required:
            stderr = result.stderr.strip()
            raise RuntimeError(
                f"Command `{_format_command(command)}` failed"
                + (f": {stderr}" if stderr else ".")
            )
        return ""
    return result.stdout.strip()


def _format_command(command: list[str]) -> str:
    return " ".join(command)


def _split_flags(flags_text: str) -> list[str]:
    return flags_text.split() if flags_text else []


def _join_flags(flags: tuple[str, ...]) -> str:
    return " ".join(_ninja_escape(flag) for flag in flags)


def _ninja_escape(value: os.PathLike[str] | str) -> str:
    return str(value).replace("$", "$$").replace(" ", "$ ")
