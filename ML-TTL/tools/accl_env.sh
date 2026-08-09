#!/usr/bin/env bash

# Shared, clone-location-independent environment for ACCL GPU runners.
accl_tool_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_root=${ACCL_PROJECT_ROOT:-$(cd "$accl_tool_dir/.." && pwd)}
repo_root=${ACCL_REPO_ROOT:-$(cd "$project_root/.." && pwd)}
odr_root=${ACCL_ODR_ROOT:-"$repo_root/third_party/open_deep_research"}
vllm_root=${ACCL_VLLM_ROOT:-"$repo_root/third_party/vllm"}
odr_python=${ACCL_ODR_PYTHON:-"$repo_root/.venv/bin/python"}
vllm_python=${ACCL_VLLM_PYTHON:-"$vllm_root/.venv/bin/python"}
model_path=${ACCL_MODEL_PATH:-"$repo_root/models/Qwen3-8B"}
gpu_id=${ACCL_GPU_ID:-0}
server_host=${ACCL_SERVER_HOST:-127.0.0.1}
server_port=${ACCL_SERVER_PORT:-8100}
server_url=${ACCL_SERVER_URL:-"http://$server_host:$server_port"}
frozen_mcp_script=${ACCL_FROZEN_MCP_PATH:-"$project_root/tools/p4z_frozen_mcp.py"}
runner_pythonpath="$project_root/src:$repo_root:$vllm_root"
if [[ -n ${PYTHONPATH:-} ]]; then
  runner_pythonpath="$runner_pythonpath:$PYTHONPATH"
fi
server_pythonpath=$runner_pythonpath

export ACCL_MODEL_PATH=$model_path
export ACCL_ODR_ROOT=$odr_root
export ACCL_VLLM_ROOT=$vllm_root
export ACCL_FROZEN_MCP_PATH=$frozen_mcp_script

accl_require_runtime() {
  local missing=0
  for executable in "$odr_python" "$vllm_python"; do
    if [[ ! -x $executable ]]; then
      echo "missing Python environment: $executable" >&2
      missing=1
    fi
  done
  if [[ ! -d $model_path ]]; then
    echo "missing model directory; set ACCL_MODEL_PATH: $model_path" >&2
    missing=1
  elif [[ ! -f $model_path/config.json ]]; then
    echo "model config is missing: $model_path/config.json" >&2
    missing=1
  else
    shopt -s nullglob
    model_weights=("$model_path"/*.safetensors "$model_path"/*.bin)
    shopt -u nullglob
    if ((${#model_weights[@]} == 0)); then
      echo "model weights are missing under: $model_path" >&2
      missing=1
    fi
  fi
  if [[ ! -f $vllm_root/vllm/v1/core/block_pool.py ]]; then
    echo "missing vendored vLLM source: $vllm_root" >&2
    missing=1
  fi
  if [[ ! -f $odr_root/src/open_deep_research/deep_researcher.py ]]; then
    echo "missing vendored Open Deep Research source: $odr_root" >&2
    missing=1
  fi
  if ((missing)); then
    return 1
  fi
}
