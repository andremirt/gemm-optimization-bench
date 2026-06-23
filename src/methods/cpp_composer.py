from __future__ import annotations

import ctypes
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.build.compiler_options import enabled_option, native_option_slug
from src.build.cpp import build_cpp_kernel
from src.methods.fortran_composer import selected_affinity_profile_for_cpu_ids
from src.methods.native_ctypes import (
    configure_profiled_signatures,
    configure_signatures,
    validate_inputs,
)


_COMPILED_CPP_COMPILERS = {
    "g++-15",
    "g++-16",
    "clang++-22",
    "icpx",
}
_COMPILED_CPP_OPTIMIZATION_LEVELS = {"O0", "O2", "O3"}
_COMPILED_CPP_CPU_TARGETS = {"none", "portable", "native"}


@dataclass(frozen=True, slots=True)
class CppKernelSpec:
    method_name: str
    build_name: str
    source_names: tuple[str, ...]
    compiler: str
    compile_flags: tuple[str, ...]
    link_flags: tuple[str, ...]
    dependency: str | None
    library_name: str
    symbol_prefix: str
    runtime_env: tuple[tuple[str, str], ...]


def prepare_cpp_naive(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "cpp_naive")
    _cpp_kernel_library(_cpp_naive_spec(options))


def run_cpp_naive(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "cpp_naive")
    spec = _cpp_naive_spec(options)
    library = _cpp_kernel_library(spec)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for cpp_naive.")


def prepare_cpp_optimized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "cpp_optimized")
    _cpp_kernel_library(_cpp_optimized_spec(options))


def run_cpp_optimized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "cpp_optimized")
    spec = _cpp_optimized_spec(options)
    profile = _selected_cpp_optimized_profile()
    library = _cpp_kernel_library(spec)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32_{profile}")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64_{profile}")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for cpp_optimized.")


def prepare_cpp_experimental(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "cpp_experimental")
    _cpp_kernel_library(_cpp_experimental_spec(options))


def run_cpp_experimental(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    validate_inputs(a, b, c, "cpp_experimental")
    spec = _cpp_experimental_spec(options)
    profile = _selected_cpp_optimized_profile()
    library = _cpp_kernel_library(spec)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32_{profile}")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64_{profile}")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for cpp_experimental.")


def _cpp_naive_spec(options: Mapping[str, str]) -> CppKernelSpec:
    compiler = _cpp_compiler(options)
    option_slug = native_option_slug(options)
    return CppKernelSpec(
        method_name="cpp_naive",
        build_name=f"naive-{compiler}-{option_slug}",
        source_names=("naive.cpp",),
        compiler=compiler,
        compile_flags=_cpp_openmp_compile_flags(compiler, options),
        link_flags=_cpp_openmp_link_flags(compiler),
        dependency=None,
        library_name=(
            "libgemm_cpp_naive_"
            f"{compiler.replace('-', '_').replace('+', 'x')}_{option_slug}.so"
        ),
        symbol_prefix="gemm_cpp_naive",
        runtime_env=(),
    )


def _cpp_optimized_spec(options: Mapping[str, str]) -> CppKernelSpec:
    compiler = _cpp_compiler(options)
    option_slug = native_option_slug(options)
    return CppKernelSpec(
        method_name="cpp_optimized",
        build_name=f"optimized-{compiler}-{option_slug}",
        source_names=("optimized.cpp",),
        compiler=compiler,
        compile_flags=_cpp_openmp_compile_flags(compiler, options),
        link_flags=_cpp_openmp_link_flags(compiler),
        dependency=None,
        library_name=(
            "libgemm_cpp_optimized_"
            f"{compiler.replace('-', '_').replace('+', 'x')}_{option_slug}.so"
        ),
        symbol_prefix="gemm_cpp_optimized",
        runtime_env=(),
    )


def _cpp_experimental_spec(options: Mapping[str, str]) -> CppKernelSpec:
    compiler = _cpp_compiler(options)
    option_slug = native_option_slug(options)
    return CppKernelSpec(
        method_name="cpp_experimental",
        build_name=f"experimental-{compiler}-{option_slug}",
        source_names=("experimental.cpp",),
        compiler=compiler,
        compile_flags=_cpp_openmp_compile_flags(compiler, options),
        link_flags=_cpp_openmp_link_flags(compiler),
        dependency=None,
        library_name=(
            "libgemm_cpp_experimental_"
            f"{compiler.replace('-', '_').replace('+', 'x')}_{option_slug}.so"
        ),
        symbol_prefix="gemm_cpp_experimental",
        runtime_env=(),
    )


def cpp_cleanup_specs(
    method_names: tuple[str, ...],
    method_base_names: Mapping[str, str] | None = None,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None = None,
) -> tuple[CppKernelSpec, ...]:
    specs = []
    for method_name in method_names:
        spec = _cpp_cleanup_spec(method_name, method_base_names, method_options)
        if spec is not None:
            specs.append(spec)
    return tuple(specs)


def _cpp_cleanup_spec(
    method_name: str,
    method_base_names: Mapping[str, str] | None,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None,
) -> CppKernelSpec | None:
    base_name = _method_base_name(method_name, method_base_names)
    options = _method_options(method_name, method_options)
    return _cpp_spec_from_base_name(base_name, options)


def _method_base_name(
    method_name: str,
    method_base_names: Mapping[str, str] | None,
) -> str:
    if method_base_names is None:
        return method_name
    return method_base_names.get(method_name, method_name)


def _method_options(
    method_name: str,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None,
) -> dict[str, str]:
    if method_options is None:
        return {}
    return dict(method_options.get(method_name, ()))


def _cpp_spec_from_base_name(
    base_name: str,
    options: Mapping[str, str],
) -> CppKernelSpec | None:
    if base_name == "cpp_naive":
        return _cpp_naive_spec(options)
    if base_name == "cpp_optimized":
        return _cpp_optimized_spec(options)
    if base_name == "cpp_experimental":
        return _cpp_experimental_spec(options)
    return None


def _cpp_compiler(options: Mapping[str, str]) -> str:
    compiler = options.get("compiler", "g++-15")
    if compiler not in _COMPILED_CPP_COMPILERS:
        raise ValueError(
            f"Unsupported compiled C++ compiler `{compiler}`. "
            f"Expected one of {tuple(sorted(_COMPILED_CPP_COMPILERS))}."
        )
    return compiler


def _cpp_compile_flags(
    compiler: str,
    options: Mapping[str, str],
) -> tuple[str, ...]:
    optimization = options.get("optimization", "O3").upper()
    if optimization not in _COMPILED_CPP_OPTIMIZATION_LEVELS:
        raise ValueError(
            f"Unsupported compiled C++ optimization level `{optimization}`. "
            f"Expected one of {tuple(sorted(_COMPILED_CPP_OPTIMIZATION_LEVELS))}."
        )

    cpu_target = options.get("cpu_target", "portable").lower()
    if cpu_target not in _COMPILED_CPP_CPU_TARGETS:
        raise ValueError(
            f"Unsupported compiled C++ CPU target `{cpu_target}`. "
            f"Expected one of {tuple(sorted(_COMPILED_CPP_CPU_TARGETS))}."
        )

    flags = ["-std=c++20", f"-{optimization}", "-fPIC"]
    if cpu_target == "portable" and compiler != "icpx":
        flags.append("-mtune=generic")
    elif cpu_target == "native":
        flags.append("-xHost" if compiler == "icpx" else "-march=native")
    if enabled_option(options, "fast_math"):
        flags.append("-fp-model=fast=2" if compiler == "icpx" else "-ffast-math")
    if enabled_option(options, "loop_unroll"):
        flags.extend(_loop_unroll_flags(compiler))
    if enabled_option(options, "debug"):
        flags.extend(("-g", "-fno-omit-frame-pointer"))
    return tuple(flags)


def _cpp_openmp_compile_flags(
    compiler: str,
    options: Mapping[str, str],
) -> tuple[str, ...]:
    flags = list(_cpp_compile_flags(compiler, options))
    for openmp_flag in _openmp_parallel_flags(compiler):
        if openmp_flag not in flags:
            flags.append(openmp_flag)
    return tuple(flags)


def _cpp_openmp_link_flags(compiler: str) -> tuple[str, ...]:
    return ("-shared", *_openmp_parallel_flags(compiler))


def _openmp_parallel_flags(compiler: str) -> tuple[str, ...]:
    if compiler == "icpx":
        return ("-qopenmp",)
    return ("-fopenmp",)


def _loop_unroll_flags(compiler: str) -> tuple[str, ...]:
    if compiler.startswith("clang++"):
        return ("-mllvm", "-unroll-threshold=512")
    return ("-funroll-loops",)


@lru_cache(maxsize=None)
def _cpp_kernel_library(spec: CppKernelSpec) -> ctypes.CDLL:
    library_path = build_cpp_kernel(spec)
    library = ctypes.CDLL(str(library_path))
    if spec.method_name in {"cpp_optimized", "cpp_experimental"}:
        configure_profiled_signatures(library, spec.symbol_prefix)
    else:
        configure_signatures(library, spec.symbol_prefix)
    return library


def _selected_cpp_optimized_profile() -> str:
    if not hasattr(os, "sched_getaffinity"):
        return "p_nosmt_e_mixed"
    affinity_profile = selected_affinity_profile_for_cpu_ids(
        tuple(os.sched_getaffinity(0))
    )
    return {
        "p-nosmt_only": "p_nosmt",
        "p-smt_only": "p_smt",
        "e_only": "e",
        "p-nosmt_e_mixed": "p_nosmt_e_mixed",
        "p-smt_e_mixed": "p_smt_e_mixed",
    }[affinity_profile]
