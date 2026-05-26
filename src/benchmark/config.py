from dataclasses import dataclass

from src.matrix.sizes import compute_matrix_sizes_mb

SUPPORTED_DTYPES = ("float32", "float64")
SUPPORTED_MONITORING_PROFILES = ("minimal", "standard", "diagnostic")
SUPPORTED_AGGREGATION_MODES = ("best", "mean", "median")
SUPPORTED_FORTRAN_COMPILERS = (
    "gfortran-15",
    "gfortran-16",
    "flang-21",
    "flang-22",
    "ifx",
)
SUPPORTED_FORTRAN_OPTIMIZATION_LEVELS = ("O0", "O2", "O3")
SUPPORTED_FORTRAN_CPU_TARGETS = ("none", "portable", "native")

METHOD_VARIANTS = {
    "fortran_mkl_gnu_openmp": (
        "fortran_mkl",
        (("threading_layer", "GNU"),),
    ),
    "fortran_mkl_intel_openmp": (
        "fortran_mkl",
        (("threading_layer", "INTEL"),),
    ),
}


def build_compiled_fortran_method_name(
    *,
    compiler: str,
    optimization: str,
    cpu_target: str,
    fast_math: bool,
    loop_unroll: bool,
    debug: bool = False,
    method: str = "naive",
) -> str:
    if method not in {"naive", "optimized", "experimental"}:
        raise ValueError(
            f"Unsupported compiled Fortran method `{method}`. "
            "Expected `naive`, `optimized`, or `experimental`."
        )
    _validate_fortran_option(
        "compiler",
        compiler,
        SUPPORTED_FORTRAN_COMPILERS,
    )
    _validate_fortran_option(
        "optimization",
        optimization,
        SUPPORTED_FORTRAN_OPTIMIZATION_LEVELS,
    )
    _validate_fortran_option(
        "cpu target",
        cpu_target,
        SUPPORTED_FORTRAN_CPU_TARGETS,
    )
    tokens = [compiler, optimization, cpu_target]
    if fast_math:
        tokens.append("fast-math")
    if loop_unroll:
        tokens.append("loop-unroll")
    if debug:
        tokens.append("debug")
    return f"fortran_{method}[{','.join(tokens)}]"


@dataclass(frozen=True, slots=True)
class MatrixConfig:
    m: int
    k: int
    n: int
    dtype_name: str


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    execution_target: str
    cpu_thread_count: int
    cpu_affinity_name: str
    cpu_affinity_cpu_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MonitoringConfig:
    monitoring_profile: str
    warmup_repeats: int
    timed_repeats: int
    aggregation_mode: str
    warmup_m: int
    warmup_k: int
    warmup_n: int


@dataclass(frozen=True, slots=True)
class BenchmarkJob:
    m: int
    k: int
    n: int
    dtype_name: str
    execution_target: str
    cpu_thread_count: int
    cpu_affinity_name: str
    cpu_affinity_cpu_ids: tuple[int, ...]
    monitoring_profile: str
    warmup_repeats: int
    timed_repeats: int
    aggregation_mode: str
    warmup_m: int
    warmup_k: int
    warmup_n: int
    methods: tuple[str, ...]
    method_base_names: dict[str, str]
    method_options: dict[str, tuple[tuple[str, str], ...]]
    matrix_sizes_mb: dict[str, float]
    minimum_live_mb: float


def build_benchmark_job(
    matrix: MatrixConfig,
    execution: ExecutionConfig,
    monitoring: MonitoringConfig,
    methods: list[str],
) -> BenchmarkJob:
    m = matrix.m
    k = matrix.k
    n = matrix.n
    dtype_name = matrix.dtype_name
    execution_target = execution.execution_target
    cpu_thread_count = execution.cpu_thread_count
    cpu_affinity_name = execution.cpu_affinity_name
    cpu_affinity_cpu_ids = execution.cpu_affinity_cpu_ids
    monitoring_profile = monitoring.monitoring_profile
    warmup_repeats = monitoring.warmup_repeats
    timed_repeats = monitoring.timed_repeats
    aggregation_mode = monitoring.aggregation_mode
    warmup_m = monitoring.warmup_m
    warmup_k = monitoring.warmup_k
    warmup_n = monitoring.warmup_n

    if min(m, k, n) < 1:
        raise ValueError("Matrix dimensions must all be at least 1.")

    if dtype_name not in SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtype `{dtype_name}`. Expected one of {SUPPORTED_DTYPES}."
        )

    if execution_target not in {"cpu", "gpu"}:
        raise ValueError(f"Unsupported execution target `{execution_target}`.")

    if execution_target == "gpu":
        raise ValueError("GPU execution is not implemented yet.")

    if cpu_thread_count < 1:
        raise ValueError("CPU thread count must be at least 1.")

    if not cpu_affinity_cpu_ids:
        raise ValueError("CPU affinity must include at least one logical CPU.")

    if cpu_thread_count > len(cpu_affinity_cpu_ids):
        raise ValueError(
            "CPU thread count cannot exceed the number of pinned logical CPUs."
        )

    if monitoring_profile not in SUPPORTED_MONITORING_PROFILES:
        raise ValueError(
            f"Unsupported monitoring profile `{monitoring_profile}`. "
            f"Expected one of {SUPPORTED_MONITORING_PROFILES}."
        )

    if warmup_repeats < 0:
        raise ValueError("Warmup repeats must be non-negative.")

    if timed_repeats < 1:
        raise ValueError("Timed repeats must be at least 1.")

    if aggregation_mode not in SUPPORTED_AGGREGATION_MODES:
        raise ValueError(
            f"Unsupported aggregation mode `{aggregation_mode}`. "
            f"Expected one of {SUPPORTED_AGGREGATION_MODES}."
        )

    if min(warmup_m, warmup_k, warmup_n) < 0:
        raise ValueError("Warmup dimensions must be 0 or positive.")

    if not methods:
        raise ValueError("Enable at least one multiply method before running.")

    method_names = tuple(methods)
    method_base_names = {}
    method_options = {}
    for method_name in method_names:
        base_name, options = _method_variant(method_name)
        method_base_names[method_name] = base_name
        method_options[method_name] = options
    matrix_sizes_mb = compute_matrix_sizes_mb(m, k, n, dtype_name)
    minimum_live_mb = (
        matrix_sizes_mb["A"] + matrix_sizes_mb["B"] + matrix_sizes_mb["C"]
    )

    return BenchmarkJob(
        m=m,
        k=k,
        n=n,
        dtype_name=dtype_name,
        execution_target=execution_target,
        cpu_thread_count=cpu_thread_count,
        cpu_affinity_name=cpu_affinity_name,
        cpu_affinity_cpu_ids=cpu_affinity_cpu_ids,
        monitoring_profile=monitoring_profile,
        warmup_repeats=warmup_repeats,
        timed_repeats=timed_repeats,
        aggregation_mode=aggregation_mode,
        warmup_m=warmup_m,
        warmup_k=warmup_k,
        warmup_n=warmup_n,
        methods=method_names,
        method_base_names=method_base_names,
        method_options=method_options,
        matrix_sizes_mb=matrix_sizes_mb,
        minimum_live_mb=minimum_live_mb,
    )


def _method_variant(method_name: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    if method_name in METHOD_VARIANTS:
        return METHOD_VARIANTS[method_name]
    if method_name.startswith("fortran_naive[") and method_name.endswith("]"):
        return _compiled_fortran_method_variant(method_name, "naive")
    if method_name.startswith("fortran_optimized[") and method_name.endswith("]"):
        return _compiled_fortran_method_variant(method_name, "optimized")
    if method_name.startswith("fortran_experimental[") and method_name.endswith("]"):
        return _compiled_fortran_method_variant(method_name, "experimental")
    return method_name, ()


def _compiled_fortran_method_variant(
    method_name: str,
    method: str,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    option_text = method_name.removeprefix(f"fortran_{method}[").removesuffix("]")
    tokens = tuple(token.strip() for token in option_text.split(",") if token.strip())
    if len(tokens) < 3:
        raise ValueError(
            "compiled Fortran method labels must include compiler, optimization, "
            "and CPU target options."
        )
    compiler, optimization, cpu_target, *option_tokens = tokens
    _validate_fortran_option(
        "compiler",
        compiler,
        SUPPORTED_FORTRAN_COMPILERS,
    )
    _validate_fortran_option(
        "optimization",
        optimization,
        SUPPORTED_FORTRAN_OPTIMIZATION_LEVELS,
    )
    _validate_fortran_option(
        "cpu target",
        cpu_target,
        SUPPORTED_FORTRAN_CPU_TARGETS,
    )
    supported_toggles = {"fast-math", "loop-unroll", "debug"}
    toggle_tokens = []
    unknown_options = []
    for option_token in option_tokens:
        if option_token in supported_toggles:
            toggle_tokens.append(option_token)
        else:
            unknown_options.append(option_token)
    if unknown_options:
        raise ValueError(
            "Unsupported compiled Fortran option(s): "
            + ", ".join(f"`{option}`" for option in sorted(unknown_options))
            + "."
        )
    toggles = set(toggle_tokens)
    options = (
        ("compiler", compiler),
        ("optimization", optimization),
        ("cpu_target", cpu_target),
        ("fast_math", str("fast-math" in toggles)),
        ("loop_unroll", str("loop-unroll" in toggles)),
        ("debug", str("debug" in toggles)),
    )
    return (f"fortran_{method}", options)


def _validate_fortran_option(
    option_name: str,
    value: str,
    supported_values: tuple[str, ...],
) -> None:
    if value not in supported_values:
        raise ValueError(
            f"Unsupported compiled Fortran {option_name} `{value}`. "
            f"Expected one of {supported_values}."
        )
