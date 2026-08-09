#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT="${3:-$accl_output_root/tokencake_reproduction_seed0.json}"
PROJECT_ROOT="$accl_repo_root"
VLLM_SOURCE="${TOKENCAKE_VLLM_SOURCE:-$accl_vllm_root}"
PYTHON="${TOKENCAKE_PYTHON:-$accl_vllm_python}"
EXTRA_ARGS=()

if [[ "${TOKENCAKE_ALLOW_ZERO_TIME_OFFLOAD:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--allow-zero-time-offload)
fi

if [[ "${OUTPUT}" != /* ]]; then
  OUTPUT="${PROJECT_ROOT}/${OUTPUT}"
fi

cd "${PROJECT_ROOT}"
VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  "${PYTHON}" -m offload.benchmarks.tokencake_benchmark \
    --model "${MODEL}" \
    --dataset "${DATA_DIR}" \
    --output "${OUTPUT}" \
    --vllm-api-profile current \
    --vllm-source "${VLLM_SOURCE}" \
    --phases "${TOKENCAKE_PHASES:-baseline_vllm,tokencake_time,tokencake_reservation_only,tokencake_priority_only,tokencake_space,tokencake_full}" \
    --workflow-count "${TOKENCAKE_WORKFLOW_COUNT:-8}" \
    --sample-index "${TOKENCAKE_SAMPLE_INDEX:-0}" \
    --min-subtasks "${TOKENCAKE_MIN_SUBTASKS:-3}" \
    --branches "${TOKENCAKE_BRANCHES:-3}" \
    --shared-tokens "${TOKENCAKE_SHARED_TOKENS:-512}" \
    --output-tokens "${TOKENCAKE_OUTPUT_TOKENS:-8}" \
    --audit-logprobs "${TOKENCAKE_AUDIT_LOGPROBS:-2}" \
    --output-margin-tolerance "${TOKENCAKE_OUTPUT_MARGIN_TOLERANCE:-0.125}" \
    --max-model-len "${TOKENCAKE_MAX_MODEL_LEN:-2048}" \
    --num-gpu-blocks-override "${TOKENCAKE_GPU_BLOCKS:-256}" \
    --gpu-memory-utilization "${TOKENCAKE_GPU_MEMORY_UTILIZATION:-0.82}" \
    --langgraph-max-num-seqs "${TOKENCAKE_MAX_NUM_SEQS:-8}" \
    --batch-size "${TOKENCAKE_BATCH_SIZE:-4}" \
    --kv-offloading-size "${TOKENCAKE_KV_OFFLOADING_SIZE:-8}" \
    --cpu-buffer-blocks "${TOKENCAKE_CPU_BUFFER_BLOCKS:-8192}" \
    --tool-mean-ms "${TOKENCAKE_TOOL_MEAN_MS:-300}" \
    --tool-cv "${TOKENCAKE_TOOL_CV:-0.8}" \
    --oracle-ttl-slack-ms "${TOKENCAKE_ORACLE_TTL_SLACK_MS:-25}" \
    --d2h-ms-per-block "${TOKENCAKE_D2H_MS_PER_BLOCK:-0.015}" \
    --h2d-ms-per-block "${TOKENCAKE_H2D_MS_PER_BLOCK:-0.015}" \
    --seed "${TOKENCAKE_SEED:-0}" \
    "${EXTRA_ARGS[@]}" \
    --strict-guardrails
