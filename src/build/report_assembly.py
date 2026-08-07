from __future__ import annotations

import json
import math
import re
from pathlib import Path

from src.build.native import run_text


VFMADD_RE = re.compile(r"\bvfmadd\d*[a-z]*\b", re.IGNORECASE)
VMUL_RE = re.compile(r"\bvmul(?:p[sd]|s[sd])\b", re.IGNORECASE)
VADD_RE = re.compile(r"\bvadd(?:p[sd]|s[sd])\b", re.IGNORECASE)
GATHER_RE = re.compile(r"\bvgather[a-z\d]*\b", re.IGNORECASE)
SCATTER_RE = re.compile(r"\bvscatter[a-z\d]*\b", re.IGNORECASE)
STACK_REF_RE = re.compile(
    r"(?:\[[^\]]*(?:rsp|esp|rbp|ebp)[^\]]*\]|[-+0-9a-fx]*\(%[re]?[sb]p\))",
    re.IGNORECASE,
)
LOAD_RE = re.compile(
    r"\b(?:vmov(?:sd|ss|upd|ups|apd|aps|dqu|dqu8|dqu16|dqu32|dqu64|q)|mov(?:sd|ss|apd|aps|ups|upd))\b",
    re.IGNORECASE,
)
STORE_RE = re.compile(
    r"\b(?:vmov(?:sd|ss|upd|ups|apd|aps|dqu|dqu8|dqu16|dqu32|dqu64|q)|mov(?:sd|ss|apd|aps|ups|upd))\b.*(?:\[[^\]]+\]|[-+0-9a-fx]*\([^)]*\))\s*,",
    re.IGNORECASE,
)
ADDRESS_RE = re.compile(
    r"\b(?:lea|add|sub|imul|shl|shr|sar|sal|inc|dec|vpadd|vpsll|vpsrl)[a-z\d]*\b",
    re.IGNORECASE,
)
VECTOR_REGISTER_RE = re.compile(r"\b([xyz]mm)\d+\b", re.IGNORECASE)

COUNT_FIELDS = (
    "vfmadd_count",
    "vmul_count",
    "vadd_count",
    "gather_count",
    "scatter_count",
    "stack_ref_count",
    "load_count",
    "store_count",
    "address_op_count",
    "hot_window_vfmadd_count",
    "hot_window_vmul_count",
    "hot_window_vadd_count",
    "hot_window_gather_count",
    "hot_window_scatter_count",
    "hot_window_stack_ref_count",
    "hot_window_load_count",
    "hot_window_store_count",
    "hot_window_address_op_count",
)

VECTOR_WIDTH_BY_REGISTER = {"xmm": 128, "ymm": 256, "zmm": 512}


def format_assembly_report_dataframe(report_df, columns):
    display_df = report_df[list(columns)].copy()
    for count_field in COUNT_FIELDS:
        if count_field in display_df.columns:
            display_df[count_field] = display_df[count_field].map(_format_count)
    return display_df


def _format_count(value):
    if value is None:
        return "-"
    try:
        if math.isnan(value):
            return "-"
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def inspect_assembly_records(
    vector_records: list[dict[str, object]],
    *,
    repo_root: Path,
    asm_report_root: Path,
    region_specs: tuple[dict[str, object], ...],
    build_name: str | None = None,
    library_path: str | None = None,
    latest: bool = False,
) -> list[dict[str, object]]:
    asm_report_root.mkdir(parents=True, exist_ok=True)
    records = _filter_build_records(
        vector_records,
        build_name=build_name,
        library_path=library_path,
        latest=latest,
    )
    asm_records = []
    for record in records:
        asm_records.extend(
            _inspect_build_record(
                record,
                repo_root=repo_root,
                asm_report_root=asm_report_root,
                region_specs=region_specs,
            )
        )
    return asm_records


def write_assembly_summary(
    asm_records: list[dict[str, object]],
    *,
    asm_report_root: Path,
    replace_libraries: set[str] | None = None,
) -> Path:
    asm_report_root.mkdir(parents=True, exist_ok=True)
    summary_path = asm_report_root / "summary.json"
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
                    str(row.get("profile", "")),
                    str(row.get("region_role", "")),
                    str(row.get("requested_symbol", "")),
                ),
            ),
            indent=2,
        )
    )
    return summary_path


def write_assembly_report_summary(
    vector_report_record: dict[str, object],
    *,
    repo_root: Path,
    asm_report_root: Path,
    region_specs: tuple[dict[str, object], ...],
) -> None:
    library_path = str(vector_report_record.get("library_path", ""))
    if not library_path:
        return
    asm_records = inspect_assembly_records(
        [vector_report_record],
        repo_root=repo_root,
        asm_report_root=asm_report_root,
        region_specs=region_specs,
        library_path=library_path,
    )
    write_assembly_summary(
        asm_records,
        asm_report_root=asm_report_root,
        replace_libraries={library_path},
    )


def _filter_build_records(
    records: list[dict[str, object]],
    *,
    build_name: str | None,
    library_path: str | None,
    latest: bool,
) -> list[dict[str, object]]:
    filtered = [
        record
        for record in records
        if _method_kind(str(record.get("build_name", ""))) is not None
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
    report_path = Path(str(record.get("report_path", "")))
    return report_path.stat().st_mtime if report_path.exists() else -1.0


def _inspect_build_record(
    record: dict[str, object],
    *,
    repo_root: Path,
    asm_report_root: Path,
    region_specs: tuple[dict[str, object], ...],
) -> list[dict[str, object]]:
    library_path = repo_root / str(record["library_path"])
    if not library_path.exists():
        return []
    build_name = str(record.get("build_name", ""))
    method_kind = _method_kind(build_name)
    if method_kind is None:
        return []

    build_key = library_path.parent.name
    symbols = _symbol_table(library_path)
    region_reports = {
        _region_key(region_report): region_report
        for region_report in record.get("region_reports", [])
        if isinstance(region_report, dict)
    }
    records = []
    for spec in region_specs:
        if spec.get("method_kind") != method_kind:
            continue
        dtype = str(spec.get("dtype", ""))
        for profile in spec.get("profiles", ("n/a",)):
            if profile not in spec.get("profiles", ("n/a",)):
                continue
            vector_report = region_reports.get(
                (
                    dtype,
                    str(profile),
                    str(spec.get("region_role", "")),
                    str(spec.get("requested_symbol", "")),
                ),
                {},
            )
            output_stem = _safe_name(
                "-".join(
                    (
                        build_name,
                        build_key,
                        dtype,
                        str(profile),
                        str(spec.get("region_role", "")),
                        str(spec.get("requested_symbol", "")),
                    )
                )
            )
            resolved_symbols, resolution_kind = _resolve_region_symbols(symbols, spec)
            asm_path = asm_report_root / f"{output_stem}.s"
            hot_loop_path = asm_report_root / f"{output_stem}_hot_loop.txt"
            row = {
                "build_name": build_name,
                "library_path": str(record["library_path"]),
                "compiler": record.get("compiler", ""),
                "compiler_version": record.get("compiler_version", ""),
                "compile_flags": record.get("compile_flags", ""),
                "dtype": dtype,
                "profile": str(profile),
                "region_role": spec.get("region_role", ""),
                "source_name": vector_report.get("source_name", spec.get("source_name", "")),
                "source_lines": vector_report.get("source_lines", ""),
                "requested_symbol": spec.get("requested_symbol", ""),
                "resolved_symbols": ", ".join(resolved_symbols),
                "resolution_kind": resolution_kind,
                "vectorized_loop_count": vector_report.get("vectorized_loop_count", 0),
                "missed_loop_count": vector_report.get("missed_loop_count", 0),
                "vector_widths": vector_report.get("vector_widths", ""),
                "nested_loop_note": vector_report.get("nested_loop_note", ""),
                "diagnostic_summary": vector_report.get("diagnostic_summary", ""),
                "asm_path": "symbol not found",
                "hot_loop_path": "",
                **{field: None for field in COUNT_FIELDS},
                "vector_register_width_bits": "",
            }
            if resolved_symbols:
                if _has_own_assembly_metrics(resolution_kind):
                    asm_parts = [
                        _disassemble_symbol(library_path, symbol)
                        for symbol in resolved_symbols
                    ]
                    asm = "\n".join(part for part in asm_parts if part)
                    summary = _assembly_summary(asm)
                    asm_path.write_text(asm)
                    hot_loop_path.write_text(str(summary.pop("hot_window")))
                    row.update(summary)
                    row["asm_path"] = str(asm_path.relative_to(repo_root))
                    row["hot_loop_path"] = str(hot_loop_path.relative_to(repo_root))
                else:
                    row["asm_path"] = ""
                    row["hot_loop_path"] = ""
            records.append(row)
    return records


def _has_own_assembly_metrics(resolution_kind: str) -> bool:
    return resolution_kind != "inlined_into_compiler_generated"


def _region_key(region_report: dict[str, object]) -> tuple[str, str, str, str]:
    return (
        str(region_report.get("dtype", "")),
        str(region_report.get("profile", "")),
        str(region_report.get("region_role", "")),
        str(region_report.get("requested_symbol", "")),
    )


def _symbol_table(binary_path: Path) -> list[dict[str, object]]:
    symbol_text = run_text(["objdump", "-t", str(binary_path)])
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


def _resolve_region_symbols(
    symbols: list[dict[str, object]],
    spec: dict[str, object],
) -> tuple[list[str], str]:
    requested_symbol = str(spec.get("requested_symbol", ""))
    source_symbol = str(spec.get("source_symbol", ""))
    region_role = str(spec.get("region_role", ""))
    requested_lower = requested_symbol.lower()
    dtype = str(spec.get("dtype", ""))
    match_names = tuple(
        name
        for name in {requested_lower, source_symbol.lower()}
        if name
    )
    exact_matches = [
        symbol
        for symbol in symbols
        if _is_exact_symbol(str(symbol["name"]).lower(), requested_lower)
    ]

    if region_role in {"parallel_body", "effective_hot_loop"}:
        candidates = _compiler_generated_matches(symbols, match_names, dtype)
        if candidates:
            return _names_by_size(candidates), "compiler_generated"
        if region_role == "parallel_body":
            return [], "inlined_or_elided"

    if region_role in {"kernel", "effective_hot_loop"}:
        extracted_matches = _extracted_symbol_matches(symbols, match_names, dtype)
        if extracted_matches:
            return _names_by_size(extracted_matches[:1]), "compiler_generated"

    if exact_matches:
        return _names_by_size(exact_matches[:1]), "exact"

    contains_matches = [
        symbol
        for symbol in symbols
        if any(name in str(symbol["name"]).lower() for name in match_names)
        and _symbol_matches_dtype(str(symbol["name"]), dtype)
    ]
    if contains_matches:
        return _names_by_size(contains_matches[:1]), "matched"

    container_symbol = str(spec.get("container_symbol", "")).lower()
    if container_symbol:
        container_matches = _extracted_symbol_matches(
            symbols,
            (container_symbol,),
            dtype,
        )
        if container_matches:
            return _names_by_size(container_matches[:1]), "inlined_into_compiler_generated"

    return [], "inlined_or_elided"


def _compiler_generated_matches(
    symbols: list[dict[str, object]],
    match_names: tuple[str, ...],
    dtype: str,
) -> list[dict[str, object]]:
    return [
        symbol
        for symbol in symbols
        if any(name in str(symbol["name"]).lower() for name in match_names)
        and _is_parallel_body_symbol(str(symbol["name"]).lower())
        and _symbol_matches_dtype(str(symbol["name"]), dtype)
    ]


def _extracted_symbol_matches(
    symbols: list[dict[str, object]],
    match_names: tuple[str, ...],
    dtype: str,
) -> list[dict[str, object]]:
    return [
        symbol
        for symbol in symbols
        if any(name in str(symbol["name"]).lower() for name in match_names)
        and _is_extracted_symbol(str(symbol["name"]).lower())
        and _symbol_matches_dtype(str(symbol["name"]), dtype)
    ]


def _is_exact_symbol(symbol_name: str, requested_symbol: str) -> bool:
    return (
        symbol_name == requested_symbol
        or symbol_name.endswith(requested_symbol)
        or symbol_name.endswith(f"{requested_symbol}_")
    )


def _is_parallel_body_symbol(symbol_name: str) -> bool:
    return any(
        token in symbol_name
        for token in (
            "_omp_fn",
            ".omp_fn",
            "dir.omp",
            "parallel",
            "outlined",
            "omp_outlined",
            "extracted",
        )
    )


def _is_extracted_symbol(symbol_name: str) -> bool:
    return ".extracted" in symbol_name


def _symbol_matches_dtype(symbol_name: str, dtype: str) -> bool:
    if dtype == "float32":
        return any(token in symbol_name for token in ("f32", "float", "IfE"))
    if dtype == "float64":
        return any(token in symbol_name for token in ("f64", "double", "IdE"))
    return True


def _names_by_size(symbols: list[dict[str, object]]) -> list[str]:
    return [
        str(symbol["name"])
        for symbol in sorted(symbols, key=lambda symbol: int(symbol["size"]), reverse=True)
        if ".cold" not in str(symbol["name"]).lower()
    ]


def _disassemble_symbol(binary_path: Path, symbol_name: str) -> str:
    try:
        return run_text(
            [
                "objdump",
                "-d",
                "-Mintel",
                f"--disassemble={symbol_name}",
                str(binary_path),
            ]
        )
    except RuntimeError:
        full_asm = run_text(["objdump", "-d", "-Mintel", str(binary_path)])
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


def _hot_window(asm: str, context_lines: int = 16) -> list[str]:
    lines = asm.splitlines()
    windows = []
    for index, line in enumerate(lines):
        if not _has_hot_instruction(line):
            continue
        start = max(0, index - context_lines)
        end = min(len(lines), start + context_lines * 2 + 1)
        window = lines[start:end]
        windows.append((_window_score(window), start, window))
    if not windows:
        return []
    return max(windows, key=lambda item: item[0:2])[2]


def _has_hot_instruction(line: str) -> bool:
    return bool(
        VFMADD_RE.search(line)
        or VMUL_RE.search(line)
        or VADD_RE.search(line)
        or GATHER_RE.search(line)
    )


def _window_score(lines: list[str]) -> tuple[int, int, int, int]:
    return (
        _count_matches(VFMADD_RE, lines),
        _count_matches(VMUL_RE, lines) + _count_matches(VADD_RE, lines),
        _count_matches(LOAD_RE, lines),
        -_count_matches(STACK_REF_RE, lines),
    )


def _count_matches(pattern: re.Pattern, lines: list[str]) -> int:
    return sum(len(pattern.findall(line)) for line in lines)


def _assembly_summary(asm: str) -> dict[str, object]:
    lines = asm.splitlines()
    hot_window = _hot_window(asm)
    vector_width = _vector_register_width(lines)
    return {
        "vfmadd_count": _count_matches(VFMADD_RE, lines),
        "vmul_count": _count_matches(VMUL_RE, lines),
        "vadd_count": _count_matches(VADD_RE, lines),
        "gather_count": _count_matches(GATHER_RE, lines),
        "scatter_count": _count_matches(SCATTER_RE, lines),
        "stack_ref_count": _count_matches(STACK_REF_RE, lines),
        "load_count": _count_matches(LOAD_RE, lines),
        "store_count": _count_matches(STORE_RE, lines),
        "address_op_count": _count_matches(ADDRESS_RE, lines),
        "hot_window_vfmadd_count": _count_matches(VFMADD_RE, hot_window),
        "hot_window_vmul_count": _count_matches(VMUL_RE, hot_window),
        "hot_window_vadd_count": _count_matches(VADD_RE, hot_window),
        "hot_window_gather_count": _count_matches(GATHER_RE, hot_window),
        "hot_window_scatter_count": _count_matches(SCATTER_RE, hot_window),
        "hot_window_stack_ref_count": _count_matches(STACK_REF_RE, hot_window),
        "hot_window_load_count": _count_matches(LOAD_RE, hot_window),
        "hot_window_store_count": _count_matches(STORE_RE, hot_window),
        "hot_window_address_op_count": _count_matches(ADDRESS_RE, hot_window),
        "vector_register_width_bits": vector_width,
        "hot_window": "\n".join(hot_window),
    }


def _vector_register_width(lines: list[str]) -> str:
    widths = {
        VECTOR_WIDTH_BY_REGISTER[match.group(1).lower()]
        for line in lines
        for match in VECTOR_REGISTER_RE.finditer(line)
        if match.group(1).lower() in VECTOR_WIDTH_BY_REGISTER
    }
    if not widths:
        return ""
    return ",".join(str(width) for width in sorted(widths))


def _safe_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)
