from __future__ import annotations

import ctypes
import importlib.util
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.system.cpu import discover_cpu_topology


_FORTRAN_SOURCE_DIR = Path(__file__).resolve().parent / "fortran"
_BUILD_HELPER_PATH = _FORTRAN_SOURCE_DIR / "build.py"
_LOADED_MKL_THREADING_LAYER: str | None = None
_COMPILED_FORTRAN_COMPILERS = {
    "gfortran-15",
    "gfortran-16",
    "flang-21",
    "flang-22",
    "ifx",
}
_COMPILED_FORTRAN_OPTIMIZATION_LEVELS = {"O0", "O2", "O3"}
_COMPILED_FORTRAN_CPU_TARGETS = {"none", "portable", "native"}


@dataclass(frozen=True, slots=True)
class FortranKernelSpec:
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


FORTRAN_KERNEL_SPECS = {
    "fortran_openblas": FortranKernelSpec(
        method_name="fortran_openblas",
        build_name="openblas-gfortran-16",
        source_names=("openblas.f90",),
        compiler="gfortran-16",
        compile_flags=("-O3", "-fPIC"),
        link_flags=("-shared",),
        dependency="openblas",
        library_name="libgemm_openblas_gfortran_16.so",
        symbol_prefix="gemm_openblas",
        runtime_env=(),
    ),
    "fortran_mkl": FortranKernelSpec(
        method_name="fortran_mkl",
        build_name="mkl-gfortran-16",
        source_names=("intel_mkl.f90",),
        compiler="gfortran-16",
        compile_flags=("-O3", "-fPIC"),
        link_flags=("-shared",),
        dependency="mkl",
        library_name="libgemm_mkl_gfortran_16.so",
        symbol_prefix="gemm_mkl",
        runtime_env=(("MKL_DYNAMIC", "FALSE"),),
    ),
}


def prepare_fortran_openblas(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    _validate_inputs(a, b, c)
    _fortran_kernel_library(FORTRAN_KERNEL_SPECS["fortran_openblas"])


def run_fortran_openblas(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    _validate_inputs(a, b, c)
    spec = FORTRAN_KERNEL_SPECS["fortran_openblas"]
    library = _fortran_kernel_library(spec)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32")(
            m,
            k,
            n,
            a,
            b,
            c,
        )
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64")(
            m,
            k,
            n,
            a,
            b,
            c,
        )
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_openblas.")


def prepare_fortran_mkl(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _validate_inputs(a, b, c)
    _mkl_library(_mkl_threading_layer_from_options(options))


def run_fortran_mkl(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _run_fortran_mkl(
        a,
        b,
        c,
        threading_layer=_mkl_threading_layer_from_options(options),
    )


def _run_fortran_mkl(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    threading_layer: str,
) -> None:
    _validate_inputs(a, b, c)
    library = _mkl_library(threading_layer)
    spec = _fortran_mkl_spec(threading_layer)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_mkl.")


def prepare_fortran_naive(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _validate_inputs(a, b, c)
    _fortran_kernel_library(_fortran_naive_spec(options))


def run_fortran_naive(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _validate_inputs(a, b, c)
    spec = _fortran_naive_spec(options)
    library = _fortran_kernel_library(spec)
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"{spec.symbol_prefix}_f32")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"{spec.symbol_prefix}_f64")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_naive.")


def prepare_fortran_optimized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _validate_inputs(a, b, c)
    _fortran_kernel_library(_fortran_optimized_spec(options))


def run_fortran_optimized(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _validate_inputs(a, b, c)
    profile = _selected_fortran_optimized_profile()
    library = _fortran_kernel_library(_fortran_optimized_spec(options))
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"gemm_optimized_f32_{profile}")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"gemm_optimized_f64_{profile}")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_optimized.")


def prepare_fortran_experimental(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _validate_inputs(a, b, c)
    _fortran_kernel_library(_fortran_experimental_spec(options))


def run_fortran_experimental(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    options: Mapping[str, str],
) -> None:
    _validate_inputs(a, b, c)
    profile = _selected_fortran_optimized_profile()
    library = _fortran_kernel_library(_fortran_experimental_spec(options))
    m, k = a.shape
    _, n = b.shape
    if a.dtype == np.float32:
        getattr(library, f"gemm_experimental_f32_{profile}")(m, k, n, a, b, c)
    elif a.dtype == np.float64:
        getattr(library, f"gemm_experimental_f64_{profile}")(m, k, n, a, b, c)
    else:
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_experimental.")


def _fortran_naive_spec(options: Mapping[str, str]) -> FortranKernelSpec:
    compiler = _fortran_naive_compiler(options)
    option_slug = _fortran_naive_option_slug(options)
    return FortranKernelSpec(
        method_name="fortran_naive",
        build_name=f"naive-{compiler}-{option_slug}",
        source_names=("naive.f90",),
        compiler=compiler,
        compile_flags=_fortran_openmp_compile_flags(compiler, options),
        link_flags=_fortran_openmp_link_flags(compiler),
        dependency=None,
        library_name=f"libgemm_naive_{compiler.replace('-', '_')}_{option_slug}.so",
        symbol_prefix="gemm_naive",
        runtime_env=(),
    )


def _fortran_optimized_spec(options: Mapping[str, str]) -> FortranKernelSpec:
    compiler = _fortran_naive_compiler(options)
    option_slug = _fortran_naive_option_slug(options)
    return FortranKernelSpec(
        method_name="fortran_optimized",
        build_name=f"optimized-{compiler}-{option_slug}",
        source_names=("optimized.f90",),
        compiler=compiler,
        compile_flags=_fortran_openmp_compile_flags(compiler, options),
        link_flags=_fortran_openmp_link_flags(compiler),
        dependency=None,
        library_name=(
            f"libgemm_optimized_{compiler.replace('-', '_')}_{option_slug}.so"
        ),
        symbol_prefix="gemm_optimized",
        runtime_env=(),
    )


def _fortran_experimental_spec(options: Mapping[str, str]) -> FortranKernelSpec:
    compiler = _fortran_naive_compiler(options)
    option_slug = _fortran_naive_option_slug(options)
    return FortranKernelSpec(
        method_name="fortran_experimental",
        build_name=f"experimental-{compiler}-{option_slug}",
        source_names=("experimental.f90",),
        compiler=compiler,
        compile_flags=_fortran_openmp_compile_flags(compiler, options),
        link_flags=_fortran_openmp_link_flags(compiler),
        dependency=None,
        library_name=(
            f"libgemm_experimental_{compiler.replace('-', '_')}_{option_slug}.so"
        ),
        symbol_prefix="gemm_experimental",
        runtime_env=(),
    )


def _fortran_mkl_spec(threading_layer: str) -> FortranKernelSpec:
    normalized_threading_layer = threading_layer.upper()
    if normalized_threading_layer in {"GNU", "INTEL"}:
        return FORTRAN_KERNEL_SPECS["fortran_mkl"]
    raise ValueError(
        "Unsupported MKL threading layer "
        f"`{threading_layer}`. Expected `GNU` or `INTEL`."
    )


def _selected_fortran_optimized_profile() -> str:
    return _fortran_symbol_profile(_selected_affinity_profile())


def _fortran_symbol_profile(affinity_profile: str) -> str:
    return {
        "p-nosmt_only": "p_nosmt",
        "p-smt_only": "p_smt",
        "e_only": "e",
        "p-nosmt_e_mixed": "p_nosmt_e_mixed",
        "p-smt_e_mixed": "p_smt_e_mixed",
    }[affinity_profile]


def selected_affinity_profile_for_cpu_ids(cpu_ids: tuple[int, ...]) -> str:
    cpu_kind_by_id = _cpu_kind_by_id()
    selected_core_kinds = {
        cpu_kind_by_id[cpu_id]
        for cpu_id in cpu_ids
        if cpu_id in cpu_kind_by_id
    }
    sibling_sets = _cpu_sibling_sets_by_id()
    selected_cpu_ids = set(cpu_ids)
    p_smt_selected = any(
        len(selected_cpu_ids.intersection(sibling_set)) > 1
        for cpu_id, sibling_set in sibling_sets.items()
        if cpu_kind_by_id.get(cpu_id) == "P"
    )
    if selected_core_kinds == {"P"}:
        if p_smt_selected:
            return "p-smt_only"
        return "p-nosmt_only"
    if selected_core_kinds == {"E"}:
        return "e_only"
    if selected_core_kinds == {"P", "E"}:
        if p_smt_selected:
            return "p-smt_e_mixed"
        return "p-nosmt_e_mixed"
    return "p-nosmt_e_mixed"


def _selected_affinity_profile() -> str:
    if not hasattr(os, "sched_getaffinity"):
        return "p-nosmt_e_mixed"
    return selected_affinity_profile_for_cpu_ids(tuple(os.sched_getaffinity(0)))


@lru_cache(maxsize=1)
def _cpu_kind_by_id() -> dict[int, str]:
    discovered_cpu = discover_cpu_topology()
    return {
        cpu_entry["cpu_id"]: cpu_entry["core_kind"]
        for cpu_entry in discovered_cpu["topology"]
    }


@lru_cache(maxsize=1)
def _cpu_sibling_sets_by_id() -> dict[int, frozenset[int]]:
    discovered_cpu = discover_cpu_topology()
    return {
        cpu_entry["cpu_id"]: frozenset(cpu_entry["sibling_cpu_ids"])
        for cpu_entry in discovered_cpu["topology"]
    }


def _fortran_naive_compiler(options: Mapping[str, str]) -> str:
    compiler = options.get("compiler", "gfortran-15")
    if compiler not in _COMPILED_FORTRAN_COMPILERS:
        raise ValueError(
            f"Unsupported compiled Fortran compiler `{compiler}`. "
            f"Expected one of {tuple(sorted(_COMPILED_FORTRAN_COMPILERS))}."
        )
    return compiler


def _fortran_naive_compile_flags(
    compiler: str,
    options: Mapping[str, str],
) -> tuple[str, ...]:
    optimization = options.get("optimization", "O3").upper()
    if optimization not in _COMPILED_FORTRAN_OPTIMIZATION_LEVELS:
        raise ValueError(
            f"Unsupported compiled Fortran optimization level `{optimization}`. "
            f"Expected one of {tuple(sorted(_COMPILED_FORTRAN_OPTIMIZATION_LEVELS))}."
        )

    cpu_target = options.get("cpu_target", "portable").lower()
    if cpu_target not in _COMPILED_FORTRAN_CPU_TARGETS:
        raise ValueError(
            f"Unsupported compiled Fortran CPU target `{cpu_target}`. "
            f"Expected one of {tuple(sorted(_COMPILED_FORTRAN_CPU_TARGETS))}."
        )

    flags = [f"-{optimization}", "-fPIC"]
    if cpu_target == "portable" and compiler != "ifx":
        flags.append("-mtune=generic")
    elif cpu_target == "native":
        flags.append("-xHost" if compiler == "ifx" else "-march=native")
    if _enabled_option(options, "fast_math"):
        flags.append("-fp-model=fast=2" if compiler == "ifx" else "-ffast-math")
    if _enabled_option(options, "loop_unroll"):
        flags.extend(_loop_unroll_flags(compiler))
    if _enabled_option(options, "debug"):
        flags.extend(_debug_flags(compiler))
    return tuple(flags)


def _fortran_openmp_compile_flags(
    compiler: str,
    options: Mapping[str, str],
) -> tuple[str, ...]:
    flags = list(_fortran_naive_compile_flags(compiler, options))
    for openmp_flag in _openmp_parallel_flags(compiler):
        if openmp_flag not in flags:
            flags.append(openmp_flag)
    return tuple(flags)


def _fortran_openmp_link_flags(compiler: str) -> tuple[str, ...]:
    return ("-shared", *_openmp_parallel_flags(compiler))


def _openmp_parallel_flags(compiler: str) -> tuple[str, ...]:
    if compiler == "ifx":
        return ("-qopenmp",)
    return ("-fopenmp",)


def _loop_unroll_flags(compiler: str) -> tuple[str, ...]:
    flags: list[str] = []
    if compiler.startswith("flang"):
        flags.extend(("-mllvm", "-unroll-threshold=512"))
    else:
        flags.append("-funroll-loops")
    return tuple(flags)


def _debug_flags(compiler: str) -> tuple[str, ...]:
    flags = ["-g"]
    if not compiler.startswith("flang"):
        flags.append("-fno-omit-frame-pointer")
    return tuple(flags)


def _fortran_naive_option_slug(options: Mapping[str, str]) -> str:
    parts = [
        options.get("optimization", "O3").lower(),
        options.get("cpu_target", "portable").lower(),
    ]
    if _enabled_option(options, "fast_math"):
        parts.append("fastmath")
    if _enabled_option(options, "loop_unroll"):
        parts.append("unroll")
    if _enabled_option(options, "debug"):
        parts.append("debug")
    return "-".join(parts)


def _enabled_option(options: Mapping[str, str], name: str) -> bool:
    return options.get(name, "False").lower() == "true"


@lru_cache(maxsize=None)
def _fortran_kernel_library(spec: FortranKernelSpec) -> ctypes.CDLL:
    build_helper = _load_build_helper()
    library_path = build_helper.build_fortran_kernel(spec)
    library = ctypes.CDLL(str(library_path))
    if spec.method_name in {"fortran_optimized", "fortran_experimental"}:
        _configure_profiled_signatures(library, spec.symbol_prefix)
    else:
        _configure_signatures(library, spec.symbol_prefix)
    return library


@lru_cache(maxsize=2)
def _mkl_library(threading_layer: str) -> ctypes.CDLL:
    normalized_threading_layer = threading_layer.upper()
    if normalized_threading_layer not in {"GNU", "INTEL"}:
        raise ValueError(
            "Unsupported MKL threading layer "
            f"`{threading_layer}`. Expected `GNU` or `INTEL`."
        )
    _set_mkl_threading_layer(normalized_threading_layer)
    return _fortran_kernel_library(_fortran_mkl_spec(normalized_threading_layer))


def fortran_mkl_runtime_env(options: Mapping[str, str]) -> dict[str, str]:
    return {
        "MKL_THREADING_LAYER": _mkl_threading_layer_from_options(options),
        "MKL_DYNAMIC": "FALSE",
    }


def _mkl_threading_layer_from_options(options: Mapping[str, str]) -> str:
    threading_layer = options.get("threading_layer", "GNU").upper()
    if threading_layer not in {"GNU", "INTEL"}:
        raise ValueError(
            "Unsupported MKL threading layer "
            f"`{threading_layer}`. Expected `GNU` or `INTEL`."
        )
    return threading_layer


def clean_stale_fortran_builds(
    method_names: tuple[str, ...],
    method_base_names: Mapping[str, str] | None = None,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None = None,
) -> None:
    specs = []
    for method_name in method_names:
        spec = _fortran_cleanup_spec(method_name, method_base_names, method_options)
        if spec is not None:
            specs.append(spec)
    if not specs:
        return
    build_helper = _load_build_helper()
    build_helper.clean_stale_builds(specs)


def _fortran_cleanup_spec(
    method_name: str,
    method_base_names: Mapping[str, str] | None,
    method_options: Mapping[str, tuple[tuple[str, str], ...]] | None,
) -> FortranKernelSpec | None:
    base_name = _method_base_name(method_name, method_base_names)
    options = _method_options(method_name, method_options)
    return _fortran_spec_from_base_name(base_name, options)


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


def _fortran_spec_from_base_name(
    base_name: str,
    options: Mapping[str, str],
) -> FortranKernelSpec | None:
    if base_name == "fortran_naive":
        return _fortran_naive_spec(options)
    if base_name == "fortran_optimized":
        return _fortran_optimized_spec(options)
    if base_name == "fortran_experimental":
        return _fortran_experimental_spec(options)
    if base_name == "fortran_mkl":
        threading_layer = _mkl_threading_layer_from_options(options)
        return _fortran_mkl_spec(threading_layer)
    return FORTRAN_KERNEL_SPECS.get(base_name)


def fortran_runtime_env(method_name: str) -> dict[str, str]:
    spec = FORTRAN_KERNEL_SPECS.get(method_name)
    return dict(spec.runtime_env) if spec is not None else {}


def _set_mkl_threading_layer(threading_layer: str) -> None:
    global _LOADED_MKL_THREADING_LAYER

    if (
        _LOADED_MKL_THREADING_LAYER is not None
        and _LOADED_MKL_THREADING_LAYER != threading_layer
    ):
        raise RuntimeError(
            "Intel MKL was already loaded with "
            f"MKL_THREADING_LAYER={_LOADED_MKL_THREADING_LAYER}. "
            "Run GNU OpenMP and Intel OpenMP MKL methods in separate benchmark "
            "worker processes."
        )
    existing_threading_layer = os.environ.get("MKL_THREADING_LAYER")
    if existing_threading_layer and existing_threading_layer.upper() != threading_layer:
        raise RuntimeError(
            "MKL_THREADING_LAYER is already set to "
            f"`{existing_threading_layer}`, but this method requires "
            f"`{threading_layer}`."
        )
    os.environ["MKL_THREADING_LAYER"] = threading_layer
    os.environ["MKL_DYNAMIC"] = "FALSE"
    _LOADED_MKL_THREADING_LAYER = threading_layer


@lru_cache(maxsize=1)
def _load_build_helper():
    spec = importlib.util.spec_from_file_location(
        "src.methods.fortran_composer_build", _BUILD_HELPER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Fortran build helper at `{_BUILD_HELPER_PATH}`.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configure_signatures(library: ctypes.CDLL, function_prefix: str) -> None:
    for name, scalar_type in (
        (f"{function_prefix}_f32", ctypes.c_float),
        (f"{function_prefix}_f64", ctypes.c_double),
    ):
        function = getattr(library, name)
        pointer_type = np.ctypeslib.ndpointer(
            dtype=_dtype_for_scalar(scalar_type),
            ndim=2,
            flags="C_CONTIGUOUS",
        )
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            pointer_type,
            pointer_type,
            pointer_type,
        ]
        function.restype = None


def _configure_profiled_signatures(library: ctypes.CDLL, function_prefix: str) -> None:
    for dtype_name, scalar_type in (
        ("f32", ctypes.c_float),
        ("f64", ctypes.c_double),
    ):
        for profile in ("p_nosmt", "p_smt", "e", "p_nosmt_e_mixed", "p_smt_e_mixed"):
            _configure_function_signature(
                library,
                f"{function_prefix}_{dtype_name}_{profile}",
                scalar_type,
            )


def _configure_function_signature(
    library: ctypes.CDLL,
    name: str,
    scalar_type,
) -> None:
    function = getattr(library, name)
    pointer_type = np.ctypeslib.ndpointer(
        dtype=_dtype_for_scalar(scalar_type),
        ndim=2,
        flags="C_CONTIGUOUS",
    )
    function.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        pointer_type,
        pointer_type,
        pointer_type,
    ]
    function.restype = None


def _dtype_for_scalar(scalar_type):
    if scalar_type is ctypes.c_float:
        return np.float32
    if scalar_type is ctypes.c_double:
        return np.float64
    raise TypeError(f"Unsupported scalar type `{scalar_type}`.")


def _validate_inputs(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    if a.ndim != 2 or b.ndim != 2 or c.ndim != 2:
        raise ValueError("fortran_openblas expects two-dimensional arrays.")
    m, k = a.shape
    b_k, n = b.shape
    if b_k != k or c.shape != (m, n):
        raise ValueError(
            "fortran_openblas received incompatible matrix shapes: "
            f"a={a.shape}, b={b.shape}, c={c.shape}."
        )
    if a.dtype != b.dtype or a.dtype != c.dtype:
        raise ValueError(
            "fortran_openblas expects matching dtypes for a, b, and c: "
            f"a={a.dtype}, b={b.dtype}, c={c.dtype}."
        )
    if a.dtype not in (np.float32, np.float64):
        raise ValueError(f"Unsupported dtype `{a.dtype}` for fortran_openblas.")
    if not (
        a.flags.c_contiguous
        and b.flags.c_contiguous
        and c.flags.c_contiguous
    ):
        raise ValueError("fortran_openblas expects C-contiguous input and output arrays.")
