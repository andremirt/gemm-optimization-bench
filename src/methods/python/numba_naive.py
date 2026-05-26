import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _numba_naive_kernel(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    m, k = a.shape
    _, n = b.shape

    # For C-contiguous inputs, i-k-j keeps B[k, :] and C[i, :] contiguous
    # in the innermost loop while reusing A[i, k] from a scalar register.
    for i in range(m):
        for k_idx in range(k):
            a_ik = a[i, k_idx]
            for j in range(n):
                c[i, j] += a_ik * b[k_idx, j]


def prepare_numba_naive(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> None:
    from src.methods.python.numba_asm import ensure_numba_assembly_report_current

    warmup_a = a[:1, :1]
    warmup_b = b[:1, :1]
    warmup_c = c[:1, :1]
    warmup_c.fill(0)
    _numba_naive_kernel(warmup_a, warmup_b, warmup_c)
    ensure_numba_assembly_report_current()


def run_numba_naive(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> None:
    _numba_naive_kernel(a, b, c)
