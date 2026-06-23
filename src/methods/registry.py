from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.methods.cpp_composer import (
    prepare_cpp_experimental,
    prepare_cpp_naive,
    prepare_cpp_optimized,
    run_cpp_experimental,
    run_cpp_naive,
    run_cpp_optimized,
)
from src.methods.fortran_composer import (
    fortran_mkl_runtime_env,
    fortran_runtime_env,
    prepare_fortran_experimental,
    prepare_fortran_naive,
    prepare_fortran_optimized,
    prepare_fortran_mkl,
    prepare_fortran_openblas,
    run_fortran_experimental,
    run_fortran_naive,
    run_fortran_optimized,
    run_fortran_mkl,
    run_fortran_openblas,
)
from src.methods.python.numba_naive import prepare_numba_naive, run_numba_naive
from src.methods.python.numba_optimized import (
    prepare_numba_optimized,
    run_numba_optimized,
)
from src.methods.python.numpy import run_numpy


MethodOptions = Mapping[str, str]
MethodFn = Callable[[np.ndarray, np.ndarray, np.ndarray, MethodOptions], None]
LegacyMethodFn = Callable[[np.ndarray, np.ndarray, np.ndarray], None]
RuntimeEnvFn = Callable[[MethodOptions], dict[str, str]]


@dataclass(frozen=True, slots=True)
class MethodSpec:
    run: MethodFn
    prepare: MethodFn | None = None
    runtime_env: dict[str, str] | None = None
    runtime_env_from_options: RuntimeEnvFn | None = None


def _ignore_options(fn: LegacyMethodFn) -> MethodFn:
    def wrapped(
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        _options: MethodOptions,
    ) -> None:
        fn(a, b, c)

    return wrapped


METHODS = {
    "numpy_openblas": MethodSpec(run=_ignore_options(run_numpy)),
    "numba_naive": MethodSpec(
        run=_ignore_options(run_numba_naive),
        prepare=_ignore_options(prepare_numba_naive),
        runtime_env={"NUMBA_THREADING_LAYER": "omp"},
    ),
    "numba_optimized": MethodSpec(
        run=_ignore_options(run_numba_optimized),
        prepare=_ignore_options(prepare_numba_optimized),
        runtime_env={"NUMBA_THREADING_LAYER": "omp"},
    ),
    "fortran_openblas": MethodSpec(
        run=_ignore_options(run_fortran_openblas),
        prepare=_ignore_options(prepare_fortran_openblas),
        runtime_env=fortran_runtime_env("fortran_openblas"),
    ),
    "fortran_mkl": MethodSpec(
        run=run_fortran_mkl,
        prepare=prepare_fortran_mkl,
        runtime_env=fortran_runtime_env("fortran_mkl"),
        runtime_env_from_options=fortran_mkl_runtime_env,
    ),
    "fortran_naive": MethodSpec(
        run=run_fortran_naive,
        prepare=prepare_fortran_naive,
    ),
    "fortran_optimized": MethodSpec(
        run=run_fortran_optimized,
        prepare=prepare_fortran_optimized,
    ),
    "fortran_experimental": MethodSpec(
        run=run_fortran_experimental,
        prepare=prepare_fortran_experimental,
    ),
    "cpp_naive": MethodSpec(
        run=run_cpp_naive,
        prepare=prepare_cpp_naive,
    ),
    "cpp_optimized": MethodSpec(
        run=run_cpp_optimized,
        prepare=prepare_cpp_optimized,
    ),
    "cpp_experimental": MethodSpec(
        run=run_cpp_experimental,
        prepare=prepare_cpp_experimental,
    ),
}


def get_method(name: str):
    try:
        return METHODS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown multiply method `{name}`.") from exc
