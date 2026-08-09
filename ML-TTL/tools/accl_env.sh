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
    if [[ ! -f $model_path/tokenizer_config.json ]]; then
      echo "tokenizer config is missing: $model_path/tokenizer_config.json" >&2
      missing=1
    fi
    if [[ ! -f $model_path/tokenizer.json && ! -f $model_path/tokenizer.model ]]; then
      echo "tokenizer data is missing under: $model_path" >&2
      missing=1
    fi
    shopt -s nullglob
    model_weights=("$model_path"/*.safetensors "$model_path"/*.bin)
    shopt -u nullglob
    if ((${#model_weights[@]} == 0)); then
      echo "model weights are missing under: $model_path" >&2
      missing=1
    fi
    if [[ -f $model_path/model.safetensors.index.json ]]; then
      if ! PYTHONDONTWRITEBYTECODE=1 "$odr_python" - "$model_path" <<'PY'
import json
import sys
from pathlib import Path

model_root = Path(sys.argv[1])
index = json.loads(
    model_root.joinpath("model.safetensors.index.json").read_text(encoding="utf-8")
)
weight_map = index.get("weight_map")
if not isinstance(weight_map, dict) or not weight_map:
    raise SystemExit("model.safetensors.index.json has no weight_map")
missing = sorted(
    name for name in set(weight_map.values()) if not model_root.joinpath(name).is_file()
)
if missing:
    raise SystemExit("missing model shards: " + ", ".join(missing))
PY
      then
        missing=1
      fi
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
