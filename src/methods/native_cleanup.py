from __future__ import annotations

from collections.abc import Mapping

from src.build.cpp import clean_stale_builds as clean_stale_cpp_build_dirs
from src.build.fortran import clean_stale_builds as clean_stale_fortran_build_dirs
from src.methods.cpp_composer import cpp_cleanup_specs
from src.methods.fortran_composer import fortran_cleanup_specs


def clean_stale_native_builds(
    method_names: tuple[str, ...],
    method_base_names: Mapping[str, str] | None = None,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None = None,
) -> None:
    fortran_specs = fortran_cleanup_specs(
        method_names,
        method_base_names,
        method_options,
    )
    if fortran_specs:
        clean_stale_fortran_build_dirs(fortran_specs)

    cpp_specs = cpp_cleanup_specs(
        method_names,
        method_base_names,
        method_options,
    )
    if cpp_specs:
        clean_stale_cpp_build_dirs(cpp_specs)
