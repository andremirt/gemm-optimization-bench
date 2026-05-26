import numpy as np


def prepare_inputs(
    m: int,
    k: int,
    n: int,
    dtype_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dtype = np.dtype(dtype_name)
    rng = np.random.default_rng()

    a = rng.random((m, k), dtype=dtype)
    b = rng.random((k, n), dtype=dtype)
    c = np.zeros((m, n), dtype=dtype)
    return a, b, c
