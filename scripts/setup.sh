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
if [[ ! -f $vllm_root/setup.py ]]; then
  echo "vendored vLLM source is missing: $vllm_root" >&2
  exit 1
fi

uv venv --python "$python_version" "$(dirname "$vllm_python")/.."
install_mode=${ACCL_VLLM_INSTALL_MODE:-precompiled}
case "$install_mode" in
  precompiled)
    vllm_wheel_commit=${VLLM_PRECOMPILED_WHEEL_COMMIT:-0ca39c4f1fc450339f57ceca6bddc2af1abe84a5}
    VLLM_USE_PRECOMPILED=1 \
      VLLM_PRECOMPILED_WHEEL_COMMIT="$vllm_wheel_commit" \
      VLLM_VERSION_OVERRIDE=0.1.dev18192+accl \
      uv pip install --python "$vllm_python" -e "$vllm_root" \
      --torch-backend=auto
    ;;
  source)
    VLLM_VERSION_OVERRIDE=0.1.dev18192+accl \
      uv pip install --python "$vllm_python" -e "$vllm_root" \
      --torch-backend=auto
    ;;
  *)
    echo "ACCL_VLLM_INSTALL_MODE must be precompiled or source" >&2
    exit 2
    ;;
esac

echo "ACCL environments are ready"
echo "Run: export ACCL_MODEL_PATH=/absolute/path/to/Qwen3-8B"
echo "Then: $repo_root/scripts/preflight.sh"
