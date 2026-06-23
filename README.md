# GEMM Optimization Bench

A Dockerized marimo notebook for profiling **GEMM (General Matrix Multiplication)** workloads across multiple implementation strategies and hardware configurations.

## Features

- Compare optimization techniques on CPU: 
  - NumPy with OpenBLAS
  - Numba JIT with naive/optimized custom kernels
  - Fortran with OpenBLAS/IntelMKL
  - Fortran with naive/optimized custom kernels with compiler support for gfortran, flang and ifx
  - C++ with naive/optimized custom kernels with compiler support for gcc, clang and icx
- *GPU support to be added*
- Kubernetes deployment support

## Quick Start

### Recommended setup

The intended default path is to run the notebook in Docker. The Docker images
provide the compiler and library stack needed to explore the full benchmark
surface without installing those toolchains on the host.

### Docker build

Several images are available to probe specific hardware and system setups:

| target        | OS           | compilers and libraries                        |
|---------------|--------------|------------------------------------------------|
| ubuntu        | Ubuntu 26.04 | GNU 15, GNU 16, LLVM 22, GNU OpenMP, OpenBLAS  |
| ubuntu-intel  | Ubuntu 26.04 | additionally Intel oneAPI 2026                 |
| fedora        | Fedora 44    | GNU 15, GNU 16, LLVM 22, GNU OpenMP, OpenBLAS  |
| fedora-intel  | Fedora 44    | additionally Intel oneAPI 2026                 |

For a specific target build the image with:

```bash
docker buildx build --target ubuntu -t optimization-bench:ubuntu .
```

### Docker run

To run the container with the source code snapshot at time of the image build,
start it with exposed system performance counters:

```bash
docker run --rm -it \
  --cap-add PERFMON \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -p 2718:2718 \
  optimization-bench:ubuntu
```

Open [`http://localhost:2718`](http://localhost:2718) to access the notebook.

### Docker development modes

To run the Docker image three practical modes are supported:

1. **Static mode** — use the source and Python environment baked into the Docker image.
2. **Source development mode** — use source code from the local workspace mounted to the image, but keep using the Python environment from the image.
3. **Dependency development mode** — use source code and a mutable Python environment from the workspace.
  
#### Static mode

Static mode uses the same run command as the default Docker path:

```bash
docker run --rm -it \
  --cap-add PERFMON \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -p 2718:2718 \
  optimization-bench:ubuntu
```

Open [`http://localhost:2718`](http://localhost:2718) to access the notebook.

#### Source development mode

For development purposes a dynamic source reload is enabled by running the container with your local development directory mounted:

```bash
docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --cap-add PERFMON \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -p 2718:2718 \
  -v "$PWD:/work/repo" \
  -e APP_DIR=/work/repo \
  -e NOTEBOOK_PATH=/work/repo/optimization-bench.py \
  optimization-bench:ubuntu
```

On source change refresh the notebook in the browser.

#### Dependency development mode

For active dependency development, use a host-owned bind-mounted virtual environment:

```bash
mkdir -p .venv-docker .uv-cache-docker

docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --cap-add PERFMON \
  --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -p 2718:2718 \
  -v "$PWD:/work/repo" \
  -v "$PWD/.venv-docker:/work/.venv" \
  -v "$PWD/.uv-cache-docker:/work/.cache/uv" \
  -e APP_DIR=/work/repo \
  -e NOTEBOOK_PATH=/work/repo/optimization-bench.py \
  -e UV_PROJECT_ENVIRONMENT=/work/.venv \
  -e UV_CACHE_DIR=/work/.cache/uv \
  optimization-bench:ubuntu
```

Inside the container dependencies can then be synchronized with:

```bash
uv sync
```

### Local Docker cleanup

Local Docker images created during the build steps are removed for each specific target:

```bash
docker image rm optimization-bench:ubuntu
```

If dependency development mode was used, the local bind-mounted environment and cache directories are removed with:

```bash
rm -rf .venv-docker .uv-cache-docker
```

### Local Python run

For a lighter local run, the marimo notebook can also be started directly when
Python 3.14 and uv are available on the host:

```bash
uv sync
uv run marimo run optimization-bench.py
```

Open [`http://localhost:2718`](http://localhost:2718) to access the notebook.

### Kubernetes deployment

#### Kubernetes development modes

Similar to the Docker development modes the Helm chart supports three practical Kubernetes modes:

1. **Static mode** — use the source and Python environment baked into the Docker image.
2. **Source development mode** — use source code mounted through a workspace PVC, but keep using the Python environment from the image.
3. **Dependency development mode** — use source code and a mutable Python environment from the workspace PVC.

#### Static mode

##### From local container registry

The project can be deployed to Kubernetes as a single marimo notebook pod. The pod exposes the marimo server, and access is provided through `kubectl port-forward`.

First, make sure the Docker image for a specific target is available in the local container registry. For MicroK8s import it via:

```bash
docker save optimization-bench:ubuntu | microk8s ctr image import -
```

The default deployment will use the `ubuntu` target:

```bash
helm --kubeconfig ~/kube.conf upgrade --install optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --create-namespace
```

To deploy from another target image or repository install the chart by:

```bash
helm --kubeconfig ~/kube.conf upgrade --install optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --create-namespace \
  --set image.repository=optimization-bench \
  --set image.tag=ubuntu-intel
```

To bind the pod port to your local machine:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench port-forward svc/optimization-bench-optimization-bench 2718:2718
```

To access the notebook visit [`http://localhost:2718`](http://localhost:2718).

##### From GitHub registry

The GitHub workflow publishes one image target per run. Pushes to `main`
build the configured target, defaulting to `ubuntu`. Manual workflow runs can
select a target from the workflow input; repository variable `DOCKER_TARGET` can
also set the default target for push builds. The published tag matches the
Dockerfile target, for example `ghcr.io/<owner>/<repo>:ubuntu`.

To use a private image for Kubernetes deployment create the namespace first (if not already existing):

```bash
kubectl --kubeconfig ~/kube.conf create namespace optimization-bench
```

Create the GitHub registry access secret:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench create secret docker-registry ghcr-optimization-bench \
  --docker-server=ghcr.io \
  --docker-username=<github-username> \
  --docker-password=<github-token-with-read-packages> \
  --docker-email=<your-email>
```

And deploy with:

```bash
helm --kubeconfig ~/kube.conf upgrade --install optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --set image.repository=ghcr.io/<owner>/optimization-bench \
  --set image.tag=ubuntu \
  --set image.pullPolicy=Always \
  --set imagePullSecrets[0].name=ghcr-optimization-bench
```

Finally, start port forwarding:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench port-forward svc/optimization-bench-optimization-bench 2718:2718
```

##### Profiling enablement

For a gradual rollout, the default deployment on Kubernetes disables the profiling features. To include profiling capabilities install with:

```bash
helm --kubeconfig ~/kube.conf upgrade --install optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --create-namespace \
  --set profiling.enabled=true
```

However, on some Kubernetes clusters this may be rejected by pod security policy/admission.


#### Source development mode

To include source file changes in the notebook of a running pod, deploy the chart with a workspace PVC:

```bash
helm --kubeconfig ~/kube.conf upgrade --install optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --create-namespace \
  --set workspace.enabled=true \
  --set app.dir=/work/repo \
  --set app.notebookPath=/work/repo/optimization-bench.py \
  --set 'extraEnv[0].name=UV_PROJECT_ENVIRONMENT' \
  --set 'extraEnv[0].value=/app/.venv'
```  

The workspace PVC is not a live mount of the local development directory. Copy or sync the repository into the pod workspace after deployment:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench get pods

kubectl --kubeconfig ~/kube.conf -n optimization-bench cp . POD_NAME:/work/repo

kubectl --kubeconfig ~/kube.conf -n optimization-bench rollout restart deployment/optimization-bench-optimization-bench
```

Repeat the `kubectl cp` command after local source changes.

Refresh the notebook in the browser to apply the changes.

#### Dependency development mode

To test dependency changes without rebuilding the image, install the chart with a workspace PVC and a mutable virtual environment:

```bash
helm --kubeconfig ~/kube.conf upgrade --install optimization-bench ./charts/optimization-bench \
  --namespace optimization-bench \
  --create-namespace \
  --set workspace.enabled=true \
  --set app.dir=/work/repo \
  --set app.notebookPath=/work/repo/optimization-bench.py \
  --set 'extraEnv[0].name=UV_PROJECT_ENVIRONMENT' \
  --set 'extraEnv[0].value=/work/.venv' \
  --set 'extraEnv[1].name=UV_CACHE_DIR' \
  --set 'extraEnv[1].value=/work/.cache/uv'
```

Copy or sync the repository into the pod workspace:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench get pods

kubectl --kubeconfig ~/kube.conf -n optimization-bench cp . POD_NAME:/work/repo
```

Open a shell inside the pod:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench exec -it POD_NAME -- bash
```

And synchronize dependencies:

```bash
uv sync
```

Finally, refresh the notebook in the browser.

### Kubernetes cleanup

Helm releases are uninstalled with:

```bash
helm --kubeconfig ~/kube.conf uninstall optimization-bench \
  --namespace optimization-bench
```

Workspace PVCs are deleted by:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench delete pvc optimization-bench-optimization-bench-workspace
```

To delete the GHCR pull secret:

```bash
kubectl --kubeconfig ~/kube.conf -n optimization-bench delete secret ghcr-optimization-bench
```

After all project resources have been removed delete the namespace:

```bash
kubectl --kubeconfig ~/kube.conf delete namespace optimization-bench
```

For MicroK8s, imported images from the MicroK8s container runtime are removed by target:

```bash
microk8s ctr images rm docker.io/library/optimization-bench:ubuntu
```

To confirm that all local images are gone:

```bash
microk8s ctr images ls | grep optimization-bench
```

## License

The source code in this repository is licensed under the MIT License. See [`LICENSE.md`](LICENSE.md).

Docker images built from this repository include third-party dependencies governed by their respective licenses.
