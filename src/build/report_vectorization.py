from __future__ import annotations

import json
import re
from pathlib import Path


def collect_report_text(
    build_dir: Path,
    patterns: tuple[str, ...] = ("*.compile.stderr", "*.compile.stdout", "*.optrpt"),
) -> str:
    report_text_parts = []
    for pattern in patterns:
        for report_path in sorted(build_dir.glob(pattern)):
            report_text = report_path.read_text(errors="replace")
            if report_text.strip():
                report_text_parts.extend((f"[{report_path.name}]", report_text))
    return "\n".join(report_text_parts)


def replace_summary_record(
    *,
    summary_path: Path,
    record: dict[str, object],
    key: str = "library_path",
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_path.exists():
        records = json.loads(summary_path.read_text())
    else:
        records = []
    records_by_key = {
        existing_record[key]: existing_record
        for existing_record in records
        if key in existing_record
    }
    records_by_key[record[key]] = record
    summary_path.write_text(
        json.dumps(
            sorted(records_by_key.values(), key=lambda row: row[key]),
            indent=2,
        )
    )


def vectorized_loop_count(report_text: str) -> int:
    return sum(
        1
        for diagnostic in vector_report_diagnostics(report_text)
        if diagnostic["status"] == "vectorized"
    )


def missed_loop_count(report_text: str) -> int:
    return sum(
        1
        for diagnostic in vector_report_diagnostics(report_text)
        if diagnostic["status"] == "missed"
    )


def region_vector_reports(
    report_text: str,
    *,
    source_paths: tuple[Path, ...],
    region_specs: tuple[dict[str, object], ...],
    source_ranges: dict[str, dict[str, tuple[int, int]]],
) -> list[dict[str, object]]:
    diagnostics = vector_report_diagnostics(report_text)
    reports = []
    for spec in region_specs:
        source_name = str(spec.get("source_name", ""))
        source_symbol = str(spec.get("source_symbol", spec.get("requested_symbol", ""))).lower()
        ranges = source_ranges.get(source_name, {})
        source_range = ranges.get(source_symbol)
        source_lines = _format_source_lines(source_range)
        for profile in spec.get("profiles", ("n/a",)):
            matching_diagnostics = _diagnostics_for_range(diagnostics, source_range)
            vectorized_count = sum(
                1
                for diagnostic in matching_diagnostics
                if diagnostic["status"] == "vectorized"
            )
            missed_count = sum(
                1
                for diagnostic in matching_diagnostics
                if diagnostic["status"] == "missed"
            )
            reports.append(
                {
                    "dtype": spec.get("dtype", ""),
                    "profile": str(profile),
                    "region_role": spec.get("region_role", ""),
                    "source_name": source_name,
                    "source_lines": source_lines,
                    "requested_symbol": spec.get("requested_symbol", ""),
                    "vectorized_loop_count": vectorized_count,
                    "missed_loop_count": missed_count,
                    "vector_widths": _vector_width_summary(matching_diagnostics),
                    "nested_loop_note": _nested_loop_note(
                        vectorized_count,
                        missed_count,
                    ),
                    "diagnostic_summary": _diagnostic_summary(matching_diagnostics),
                }
            )
    return reports


def vector_report_diagnostics(report_text: str) -> list[dict[str, object]]:
    diagnostics = []
    current_loop_line = None
    for report_line in report_text.splitlines():
        loop_line = _vector_report_loop_line_number(report_line)
        if loop_line is not None:
            current_loop_line = loop_line
        vector_width = _vector_report_width(report_line)
        status = _vector_report_line_status(report_line)
        if status is None:
            if vector_width:
                _attach_vector_width(
                    diagnostics,
                    loop_line=current_loop_line,
                    vector_width=vector_width,
                )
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
                "vector_width": vector_width,
                "message": _compact_message(report_line),
            }
        )
    return diagnostics


def _attach_vector_width(
    diagnostics: list[dict[str, object]],
    *,
    loop_line: int | None,
    vector_width: str,
) -> None:
    if loop_line is None:
        return
    for diagnostic in reversed(diagnostics):
        if diagnostic.get("status") != "vectorized":
            continue
        if diagnostic.get("line") != loop_line:
            continue
        if diagnostic.get("vector_width"):
            continue
        diagnostic["vector_width"] = vector_width
        return


def _diagnostics_for_range(
    diagnostics: list[dict[str, object]],
    source_range: tuple[int, int] | None,
) -> list[dict[str, object]]:
    if source_range is None:
        return []
    start_line, end_line = source_range
    return [
        diagnostic
        for diagnostic in diagnostics
        if isinstance(diagnostic["line"], int)
        and start_line <= int(diagnostic["line"]) <= end_line
    ]


def _format_source_lines(source_range: tuple[int, int] | None) -> str:
    if source_range is None:
        return ""
    return f"{source_range[0]}-{source_range[1]}"


def _vector_width_summary(diagnostics: list[dict[str, object]]) -> str:
    widths = {
        str(diagnostic.get("vector_width", ""))
        for diagnostic in diagnostics
        if diagnostic.get("vector_width")
    }
    return ", ".join(sorted(widths))


def _nested_loop_note(vectorized_count: int, missed_count: int) -> str:
    if vectorized_count and missed_count:
        return "mixed nested-loop diagnostics"
    if vectorized_count:
        return "vectorized diagnostics present"
    if missed_count:
        return "missed diagnostics only"
    return ""


def _diagnostic_summary(diagnostics: list[dict[str, object]]) -> str:
    messages = []
    seen = set()
    for diagnostic in diagnostics:
        message = str(diagnostic.get("message", ""))
        if not message or message in seen:
            continue
        seen.add(message)
        messages.append(message)
        if len(messages) >= 3:
            break
    return " | ".join(messages)


def _vector_report_loop_line_number(report_line: str) -> int | None:
    loop_match = re.search(
        r"LOOP BEGIN at .*?\.(?:f90|cpp|cc|cxx|C)\s*\(\s*(\d+)\s*,",
        report_line,
        re.IGNORECASE,
    )
    if loop_match:
        return int(loop_match.group(1))
    return None


def _vector_report_line_number(report_line: str) -> int | None:
    colon_match = re.search(r"\.(?:f90|cpp|cc|cxx|C):(\d+):\d+", report_line)
    if colon_match:
        return int(colon_match.group(1))
    paren_match = re.search(
        r"\.(?:f90|cpp|cc|cxx|C)\s*\(\s*(\d+)\s*,",
        report_line,
        re.IGNORECASE,
    )
    if paren_match:
        return int(paren_match.group(1))
    return None


def _vector_report_line_status(report_line: str) -> str | None:
    if re.search(
        r"\bnot vectorized\b|LOOP WAS NOT VECTORIZED|\bmissed\b|couldn't vectorize|cannot vectorize",
        report_line,
        re.IGNORECASE,
    ):
        return "missed"
    if (
        re.search(
            r"\bvectorized\b|LOOP WAS VECTORIZED|vectorization performed",
            report_line,
            re.IGNORECASE,
        )
        and not re.search(r"\bnot vectorized\b", report_line, re.IGNORECASE)
    ):
        return "vectorized"
    return None


def _vector_report_width(report_line: str) -> str:
    byte_match = re.search(r"using\s+(\d+)\s+byte vectors", report_line, re.IGNORECASE)
    if byte_match:
        return f"{byte_match.group(1)}B"
    length_match = re.search(r"vector length\s+(\d+)", report_line, re.IGNORECASE)
    if length_match:
        return f"VL{length_match.group(1)}"
    return ""


def _compact_message(report_line: str) -> str:
    stripped = report_line.strip()
    if not stripped:
        return ""
    stripped = re.sub(r"^.*?/(?:src|work/repo/src)/", "src/", stripped)
    if len(stripped) > 180:
        return stripped[:177] + "..."
    return stripped
