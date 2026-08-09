#!/usr/bin/env bash

# Clone-location-independent defaults shared by historical compatibility runners.
_accl_compat_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
accl_repo_root=${ACCL_REPO_ROOT:-$(cd "$_accl_compat_dir/../.." && pwd)}
accl_offload_root="$accl_repo_root/offload"
accl_model_path=${ACCL_MODEL_PATH:-"$accl_repo_root/models/Qwen3-8B"}
accl_data_root=${ACCL_DATA_ROOT:-"$accl_repo_root/datasets"}
accl_vllm_root=${ACCL_VLLM_ROOT:-"$accl_repo_root/third_party/vllm"}
accl_vllm_python=${ACCL_VLLM_PYTHON:-"$accl_vllm_root/.venv/bin/python"}
accl_output_root=${ACCL_OUTPUT_ROOT:-"$accl_repo_root/runs/offload"}
accl_deps_root=${ACCL_DEPS_ROOT:-"$accl_repo_root/.deps"}
