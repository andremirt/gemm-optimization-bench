from __future__ import annotations

import ctypes

import numpy as np


PROFILES = ("p_nosmt", "p_smt", "e", "p_nosmt_e_mixed", "p_smt_e_mixed")


def configure_signatures(library: ctypes.CDLL, function_prefix: str) -> None:
    for name, scalar_type in (
        (f"{function_prefix}_f32", ctypes.c_float),
        (f"{function_prefix}_f64", ctypes.c_double),
    ):
        configure_function_signature(library, name, scalar_type)


def configure_profiled_signatures(
    library: ctypes.CDLL,
    function_prefix: str,
) -> None:
    for dtype_name, scalar_type in (
        ("f32", ctypes.c_float),
        ("f64", ctypes.c_double),
    ):
        for profile in PROFILES:
            configure_function_signature(
                library,
                f"{function_prefix}_{dtype_name}_{profile}",
                scalar_type,
            )


def configure_function_signature(library: ctypes.CDLL, name: str, scalar_type) -> None:
    function = getattr(library, name)
    pointer_type = np.ctypeslib.ndpointer(
        dtype=dtype_for_scalar(scalar_type),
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


def dtype_for_scalar(scalar_type):
    if scalar_type is ctypes.c_float:
        return np.float32
    if scalar_type is ctypes.c_double:
        return np.float64
    raise TypeError(f"Unsupported scalar type `{scalar_type}`.")


def validate_inputs(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    method_name: str,
) -> None:
    if a.ndim != 2 or b.ndim != 2 or c.ndim != 2:
        raise ValueError(f"{method_name} expects two-dimensional arrays.")
    m, k = a.shape
    b_k, n = b.shape
    if b_k != k or c.shape != (m, n):
        raise ValueError(
            f"{method_name} received incompatible matrix shapes: "
            f"a={a.shape}, b={b.shape}, c={c.shape}."
        )
    if a.dtype != b.dtype or a.dtype != c.dtype:
        raise ValueError(
            f"{method_name} expects matching dtypes for a, b, and c: "
            f"a={a.dtype}, b={b.dtype}, c={c.dtype}."
        )
    if a.dtype not in (np.float32, np.float64):
        raise ValueError(f"Unsupported dtype `{a.dtype}` for {method_name}.")
    if not (
        a.flags.c_contiguous
        and b.flags.c_contiguous
        and c.flags.c_contiguous
    ):
        raise ValueError(
            f"{method_name} expects C-contiguous input and output arrays."
        )

