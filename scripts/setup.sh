#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/.." && pwd)
python_version=${ACCL_PYTHON_VERSION:-3.12}

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required: https://docs.astral.sh/uv/" >&2
  exit 1
fi

cd "$repo_root"
uv sync --locked --python "$python_version"

if [[ ${ACCL_SKIP_VLLM_INSTALL:-0} == 1 ]]; then
  echo "ACCL CPU/ODR environment ready; vLLM installation skipped"
  exit 0
fi

vllm_root=${ACCL_VLLM_ROOT:-"$repo_root/third_party/vllm"}
vllm_python=${ACCL_VLLM_PYTHON:-"$vllm_root/.venv/bin/python"}
vllm_env=$(dirname "$(dirname "$vllm_python")")
torch_backend=${ACCL_TORCH_BACKEND:-cu130}
vllm_cuda_version=${ACCL_VLLM_MAIN_CUDA_VERSION:-13.0}
vllm_wheel_variant=${ACCL_VLLM_WHEEL_VARIANT:-cu130}
vllm_constraints=${ACCL_VLLM_CONSTRAINTS:-"$vllm_root/requirements/accl-cu130-runtime.txt"}
if [[ ! -f $vllm_root/setup.py ]]; then
  echo "vendored vLLM source is missing: $vllm_root" >&2
  exit 1
fi
if [[ ! -f $vllm_constraints ]]; then
  echo "vLLM constraints are missing: $vllm_constraints" >&2
  exit 1
fi
if [[ $torch_backend != cu130 && -z ${ACCL_VLLM_CONSTRAINTS:-} ]]; then
  echo "set ACCL_VLLM_CONSTRAINTS when ACCL_TORCH_BACKEND is not cu130" >&2
  exit 2
fi

if [[ ! -x $vllm_python ]]; then
  uv venv --allow-existing --python "$python_version" "$vllm_env"
fi
install_mode=${ACCL_VLLM_INSTALL_MODE:-precompiled}
case "$install_mode" in
  precompiled)
    vllm_wheel_commit=${VLLM_PRECOMPILED_WHEEL_COMMIT:-0ca39c4f1fc450339f57ceca6bddc2af1abe84a5}
    VLLM_MAIN_CUDA_VERSION="$vllm_cuda_version" \
      VLLM_USE_PRECOMPILED=1 \
      VLLM_PRECOMPILED_WHEEL_COMMIT="$vllm_wheel_commit" \
      VLLM_PRECOMPILED_WHEEL_VARIANT="$vllm_wheel_variant" \
      VLLM_VERSION_OVERRIDE=0.1.dev18192+accl \
      uv pip install --python "$vllm_python" -e "$vllm_root" \
      --constraints "$vllm_constraints" \
      --build-constraints "$vllm_constraints" \
      --torch-backend "$torch_backend"
    ;;
  source)
    VLLM_MAIN_CUDA_VERSION="$vllm_cuda_version" \
      VLLM_USE_PRECOMPILED=0 \
      VLLM_VERSION_OVERRIDE=0.1.dev18192+accl \
      uv pip install --python "$vllm_python" -e "$vllm_root" \
      --constraints "$vllm_constraints" \
      --build-constraints "$vllm_constraints" \
      --torch-backend "$torch_backend"
    ;;
  *)
    echo "ACCL_VLLM_INSTALL_MODE must be precompiled or source" >&2
    exit 2
    ;;
esac

echo "ACCL environments are ready"
echo "Run: export ACCL_MODEL_PATH=/absolute/path/to/Qwen3-8B"
echo "Then: $repo_root/scripts/preflight.sh"
