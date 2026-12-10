#!/usr/bin/env bash
set -euo pipefail

task_dir=$(cd "$(dirname "$0")/.." && pwd)
python="$task_dir/.venv/bin/python"
constraints="$task_dir/requirements-attention.txt"
gpu=$("$python" - <<'PY'
import sys, torch
if sys.platform == 'linux' and torch.cuda.is_available() and torch.version.cuda:
    major, minor = torch.cuda.get_device_capability()
    print(torch.__version__.split('+')[0], torch.version.cuda, int(torch.compiled_with_cxx11_abi()),
          f'{major}{minor}', f'cp{sys.version_info.major}{sys.version_info.minor}')
PY
)
if [[ -z "$gpu" ]]; then
    echo "Skipping the Qwen CUDA kernels on this host."
    exit 0
fi
read -r torch_version cuda_version abi sm python_tag <<< "$gpu"
"$python" -m pip install -c "$constraints" fla-core

conv_version=$(sed -n 's/^causal-conv1d==//p' "$constraints")
build_tag="pt${torch_version}.cu${cuda_version//./}.abi${abi}.sm${sm}"
wheel_dir="$task_dir/artifacts/kernel-wheels"
wheel="$wheel_dir/causal_conv1d-${conv_version}+${build_tag}-${python_tag}-${python_tag}-linux_$(uname -m).whl"
if "$python" - "${conv_version}+${build_tag}" <<'PY'
import importlib.metadata as md, sys, torch
try:
    import causal_conv1d_cuda
    sys.exit(0 if md.version('causal-conv1d') == sys.argv[1] else 1)
except (ImportError, OSError, md.PackageNotFoundError):
    sys.exit(1)
PY
then
    exit 0
fi
if [[ ! -f "$wheel" ]]; then
    mkdir -p "$wheel_dir"
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    "$python" -m pip install setuptools wheel packaging ninja
    # The source release uses PyTorch headers and ABI information from this venv.
    nvcc=$(command -v nvcc || true)
    if [[ -n "$nvcc" ]]; then nvcc=$(readlink -f "$nvcc"); fi
    export CUDA_HOME="${CUDA_HOME:-${nvcc%/bin/nvcc}}"
    if [[ -z "$CUDA_HOME" ]]; then CUDA_HOME=/usr/local/cuda; fi
    if [[ -d "$CUDA_HOME" ]]; then CUDA_HOME=$(cd "$CUDA_HOME" && pwd -P); fi
    if ! "$CUDA_HOME/bin/nvcc" --version 2>/dev/null | grep -Fq "release ${cuda_version},"; then
        if [[ "$cuda_version" != 13.0 ]]; then
            echo "Set CUDA_HOME to the CUDA ${cuda_version} toolkit to build causal-conv1d." >&2
            exit 1
        fi
        "$python" -m pip install --no-deps --target "$work/toolkit" \
            nvidia-cuda-nvcc==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-crt==13.0.88 \
            nvidia-cuda-cccl==13.0.85 nvidia-cuda-runtime==13.0.96
        CUDA_HOME="$work/toolkit/nvidia/cu13"
        ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
        # The PyTorch wheel carries the cuBLAS and cuSPARSE headers.
        runtime_include=$("$python" -c "from importlib.metadata import distribution; print(distribution('nvidia-cublas').locate_file('nvidia/cu13/include'))")
        export CPATH="$CUDA_HOME/include/cccl:$runtime_include${CPATH:+:$CPATH}"
    fi
    ninja_bin=$("$python" - <<'PY'
from importlib.metadata import distribution
ninja = distribution("ninja")
print(next(ninja.locate_file(f).resolve().parent for f in ninja.files if f.name == "ninja" and ninja.locate_file(f).is_file()))
PY
)
    export PATH="$task_dir/.venv/bin:$ninja_bin:$CUDA_HOME/bin:$PATH"
    # Upstream adds architectures explicitly, so TORCH_CUDA_ARCH_LIST alone is ignored.
    cat > "$work/nvcc-local" <<'PY'
#!/usr/bin/env python3
import os, sys
args = iter(sys.argv[1:])
flags = []
for arg in args:
    if arg == "-gencode":
        next(args)
    else:
        flags.append(arg)
sm = os.environ["POETRY_BUILD_SM"]
nvcc = os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc")
os.execv(nvcc, [nvcc, "-gencode", f"arch=compute_{sm},code=sm_{sm}", *flags])
PY
    chmod +x "$work/nvcc-local"
    "$python" -m pip download --no-build-isolation --no-deps --no-binary causal-conv1d \
        -c "$constraints" causal-conv1d -d "$work"
    tar -xf "$work/causal_conv1d-${conv_version}.tar.gz" -C "$work"
    CAUSAL_CONV1D_FORCE_BUILD=TRUE CAUSAL_CONV1D_LOCAL_VERSION="$build_tag" \
        POETRY_BUILD_SM="$sm" PYTORCH_NVCC="$work/nvcc-local" MAX_JOBS="${MAX_JOBS:-2}" \
        "$python" -m pip wheel --no-build-isolation --no-deps --no-cache-dir --no-index \
        "$work/causal_conv1d-${conv_version}" -w "$wheel_dir"
fi
"$python" -m pip install --no-deps "$wheel"
