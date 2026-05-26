import numpy as np


def compute_matrix_sizes_mb(
    m: int,
    k: int,
    n: int,
    dtype_name: str,
) -> dict[str, float]:
    itemsize = np.dtype(dtype_name).itemsize
    scale = 1024**2
    return {
        "A": (m * k * itemsize) / scale,
        "B": (k * n * itemsize) / scale,
        "C": (m * n * itemsize) / scale,
    }
