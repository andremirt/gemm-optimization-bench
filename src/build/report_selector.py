from __future__ import annotations

from src.build.compiler_options import native_option_slug


def library_name_matches(
    library_path: str,
    *,
    library_prefix: str,
    library_suffix: str,
) -> bool:
    return library_path.startswith(library_prefix) and library_path.endswith(
        library_suffix
    )


def matching_vector_report_rows(report_df, selected_report: dict[str, object]) -> list:
    matching_rows = []
    if "library_path" not in report_df:
        return matching_rows
    for _, report_row in report_df.iterrows():
        if library_name_matches(
            str(report_row["library_path"]),
            library_prefix=str(selected_report["library_prefix"]),
            library_suffix=str(selected_report["library_suffix"]),
        ):
            matching_rows.append(report_row.copy())
    return matching_rows
