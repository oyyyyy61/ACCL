#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../accl_paths.sh"

ENV_DIR="${VLLM010_ENV_DIR:-$accl_deps_root/vllm010}"
BASE_ENV="${VLLM010_BASE_ENV:-}"
BASE_PYTHON="${VLLM010_BASE_PYTHON:-${ACCL_VLLM_PYTHON:-3.12}}"
PYTHONPATH_DIR="${VLLM010_PYTHONPATH_DIR:-$accl_deps_root/vllm010-pythonpath}"
PROJECT_OFFLOAD="$accl_offload_root"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  if [[ -n "${BASE_ENV}" ]]; then
    conda create -y --prefix "${ENV_DIR}" --clone "${BASE_ENV}"
  else
    uv venv --python "${BASE_PYTHON}" "${ENV_DIR}"
  fi
fi
uv pip install \
  --python "${ENV_DIR}/bin/python" \
  --index-url "${VLLM010_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
  --requirement "${SCRIPT_DIR}/requirements.txt"
uv pip uninstall --python "${ENV_DIR}/bin/python" outlines

mkdir -p "${PYTHONPATH_DIR}"
ln -sfn "${PROJECT_OFFLOAD}" "${PYTHONPATH_DIR}/offload"

PYTHONPATH="${PYTHONPATH_DIR}" OFFLOAD_VLLM_SOURCE=environment \
  "${ENV_DIR}/bin/python" - <<'PY'
import vllm

assert vllm.__version__.startswith("0.10."), vllm.__version__
print(f"vLLM environment ready: {vllm.__version__} ({vllm.__file__})")
PY
