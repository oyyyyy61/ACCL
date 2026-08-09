#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 3 ]]; then
  echo "usage: $0 [MODEL [DATASET [OUTPUT_JSON]]]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATASET="${2:-$accl_data_root}"
OUTPUT="${3:-$accl_output_root/vllm010_baseline_smoke.json}"
ENV_DIR="${VLLM010_ENV_DIR:-$accl_deps_root/vllm010}"
PYTHONPATH_DIR="${VLLM010_PYTHONPATH_DIR:-$accl_deps_root/vllm010-pythonpath}"
PYTHON="${VLLM010_PYTHON:-${ACCL_VLLM_PYTHON:-$ENV_DIR/bin/python}}"
LOAD_FORMAT="${VLLM010_LOAD_FORMAT:-auto}"
GPU_MEMORY_UTILIZATION="${VLLM010_GPU_MEMORY_UTILIZATION:-0.75}"
SAMPLE_COUNT="${VLLM010_SAMPLE_COUNT:-1}"
REPEAT="${VLLM010_REPEAT:-1}"
WARMUP_RUNS="${VLLM010_WARMUP_RUNS:-0}"
PROJECT_ROOT="$accl_repo_root"
if [[ "${OUTPUT}" != /* ]]; then
  OUTPUT="${PROJECT_ROOT}/${OUTPUT}"
fi

cd "${PROJECT_ROOT}"
PYTHONPATH="${PYTHONPATH_DIR}:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}" \
  VLLM_USE_V1=1 OFFLOAD_VLLM_SOURCE=environment \
  "${PYTHON}" \
  -m offload.benchmarks.dag_policy_kv_offload_benchmark \
  --vllm-api-profile v0.10 \
  --vllm-source environment \
  --model "${MODEL}" \
  --dataset "${DATASET}" \
  --output "${OUTPUT}" \
  --sample-count "${SAMPLE_COUNT}" \
  --branches 2 \
  --shared-tokens 256 \
  --output-tokens 1 \
  --repeat "${REPEAT}" \
  --warmup-runs "${WARMUP_RUNS}" \
  --load-format "${LOAD_FORMAT}" \
  --max-model-len 1024 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --num-gpu-blocks-override 0 \
  --kv-offloading-size 0
