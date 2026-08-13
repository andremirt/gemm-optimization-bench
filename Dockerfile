# syntax=docker/dockerfile:1.7

FROM ghcr.io/astral-sh/uv:latest AS uv

FROM ubuntu:26.04 AS ubuntu-base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/optimization-bench-venv \
    UV_PYTHON=/usr/bin/python3 \
    UV_NO_MANAGED_PYTHON=1 \
    MARIMO_HOST=0.0.0.0 \
    MARIMO_PORT=2718 \
    APP_DIR=/app \
    NOTEBOOK_PATH=/app/optimization-bench.py

FROM ubuntu-base AS ubuntu-toolchain

RUN set -eux; \
    mkdir -p /work && chmod 1777 /work; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        curl \
        ca-certificates \
        git \
        pciutils \
        linux-perf \
        build-essential \
        gcc-15 \
        g++-15 \
        gfortran-15 \
        gcc-16 \
        g++-16 \
        gfortran-16 \
        clang-22 \
        flang-22 \
        libomp-22-dev \
        ninja-build \
        pkg-config \
        libopenblas-openmp-dev; \
    rm -rf /var/lib/apt/lists/*; \
    command -v perf; \
    perf --version || true; \
    gfortran-15 --version; \
    gfortran-16 --version; \
    clang++-22 --version; \
    flang-22 --version

FROM ubuntu-toolchain AS ubuntu

COPY --from=uv /uv /uvx /usr/local/bin/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM ubuntu-toolchain AS ubuntu-intel-toolchain

ENV ONEAPI_ROOT=/opt/intel/oneapi \
    MKLROOT=/opt/intel/oneapi/mkl/latest \
    PATH=/opt/intel/oneapi/compiler/latest/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/latest/lib:/opt/intel/oneapi/mkl/latest/lib:/opt/intel/oneapi/mkl/latest/lib/intel64

RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gnupg; \
    curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
        | gpg --dearmor -o /usr/share/keyrings/oneapi-archive-keyring.gpg; \
    echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
        > /etc/apt/sources.list.d/oneAPI.list; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        intel-oneapi-compiler-dpcpp-cpp \
        intel-oneapi-compiler-fortran \
        intel-oneapi-mkl-core-devel; \
    rm -rf /var/lib/apt/lists/*; \
    icpx --version; \
    ifx --version; \
    test -d "${MKLROOT}"

FROM ubuntu-intel-toolchain AS ubuntu-intel

COPY --from=uv /uv /uvx /usr/local/bin/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM nvidia/cuda:13.3.1-devel-ubuntu26.04 AS ubuntu-cuda

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/optimization-bench-venv \
    UV_PYTHON=/usr/bin/python3 \
    UV_NO_MANAGED_PYTHON=1 \
    MARIMO_HOST=0.0.0.0 \
    MARIMO_PORT=2718 \
    APP_DIR=/app \
    NOTEBOOK_PATH=/app/optimization-bench.py

RUN set -eux; \
    mkdir -p /work && chmod 1777 /work; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        curl \
        ca-certificates \
        git \
        pciutils \
        linux-tools-common \
        linux-tools-generic \
        build-essential \
        gcc \
        g++ \
        gfortran \
        gcc-14 \
        g++-14 \
        gfortran-14 \
        flang-20 \
        libomp-20-dev \
        ninja-build \
        pkg-config \
        libopenblas-openmp-dev; \
    rm -rf /var/lib/apt/lists/*; \
    if ! command -v perf >/dev/null 2>&1; then \
        PERF_BIN="$(find /usr/lib -path '*linux-tools*' -name perf -print | sort -V | tail -1)"; \
        test -n "${PERF_BIN}"; \
        ln -sf "${PERF_BIN}" /usr/local/bin/perf; \
    fi; \
    command -v perf; \
    perf --version || true; \
    gfortran --version; \
    gfortran-14 --version; \
    flang-20 --version; \
    nvcc --version

COPY --from=uv /uv /uvx /usr/local/bin/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM fedora:44 AS fedora-toolchain

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/optimization-bench-venv \
    UV_PYTHON=/usr/bin/python3 \
    UV_NO_MANAGED_PYTHON=1 \
    MARIMO_HOST=0.0.0.0 \
    MARIMO_PORT=2718 \
    APP_DIR=/app \
    NOTEBOOK_PATH=/app/optimization-bench.py

RUN set -eux; \
    mkdir -p /work && chmod 1777 /work; \
    dnf -y update; \
    dnf -y install \
        python3 \
        python3-devel \
        python3-pip \
        python3-virtualenv \
        curl \
        ca-certificates \
        gnupg2 \
        git \
        pciutils \
        perf \
        make \
        gcc15 \
        gcc15-c++ \
        gcc15-gfortran \
        gcc \
        gcc-c++ \
        gcc-gfortran \
        clang \
        flang \
        libomp-devel \
        ninja-build \
        pkgconf-pkg-config \
        openblas-openmp \
        openblas-devel \
        flexiblas-devel; \
    ln -sf /usr/bin/clang++ /usr/local/bin/clang++-22; \
    ln -sf /usr/bin/gfortran /usr/local/bin/gfortran-16; \
    dnf clean all; \
    rm -rf /var/cache/dnf; \
    command -v perf; \
    perf --version || true; \
    gfortran-15 --version; \
    gfortran-16 --version; \
    clang++-22 --version; \
    flang-22 --version

FROM fedora-toolchain AS fedora

COPY --from=uv /uv /uvx /usr/local/bin/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]

FROM fedora-toolchain AS fedora-intel-toolchain

ENV ONEAPI_ROOT=/opt/intel/oneapi \
    MKLROOT=/opt/intel/oneapi/mkl/latest \
    PATH=/opt/intel/oneapi/compiler/latest/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/latest/lib:/opt/intel/oneapi/mkl/latest/lib:/opt/intel/oneapi/mkl/latest/lib/intel64
    
RUN set -eux; \
    rpm --import https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB; \
    printf '%s\n' \
        '[oneAPI]' \
        'name=Intel oneAPI repository' \
        'baseurl=https://yum.repos.intel.com/oneapi' \
        'enabled=1' \
        'gpgcheck=1' \
        'repo_gpgcheck=1' \
        'gpgkey=https://yum.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB' \
        > /etc/yum.repos.d/oneAPI.repo; \
    dnf -y install \
        intel-oneapi-compiler-dpcpp-cpp \
        intel-oneapi-compiler-fortran \
        intel-oneapi-mkl-core-devel; \
    dnf clean all; \
    rm -rf /var/cache/dnf; \
    icpx --version; \
    ifx --version; \
    test -d "${MKLROOT}"

FROM fedora-intel-toolchain AS fedora-intel

COPY --from=uv /uv /uvx /usr/local/bin/

WORKDIR ${APP_DIR}

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY optimization-bench.py README.md ./

RUN uv sync --locked

EXPOSE 2718

CMD ["sh", "-lc", "cd \"$APP_DIR\" && exec uv run --python \"$UV_PYTHON\" marimo run \"$NOTEBOOK_PATH\" --host \"$MARIMO_HOST\" --port \"$MARIMO_PORT\" --headless"]
