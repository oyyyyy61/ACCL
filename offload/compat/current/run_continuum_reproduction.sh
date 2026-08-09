#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT="${3:-$accl_output_root/continuum_current_qwen3_8b_agentrix.json}"
PROJECT_ROOT="$accl_repo_root"
PYTHON="${CONTINUUM_CURRENT_PYTHON:-$accl_vllm_python}"

if [[ "${OUTPUT}" != /* ]]; then
  OUTPUT="${PROJECT_ROOT}/${OUTPUT}"
fi

cd "${PROJECT_ROOT}"
PYTHONPATH="${PROJECT_ROOT}" VLLM_WORKER_MULTIPROC_METHOD=spawn \
  "${PYTHON}" -m offload.benchmarks.continuum_ttl_benchmark \
  --vllm-api-profile current \
  --model "${MODEL}" \
  --data-dir "${DATA_DIR}" \
  --output "${OUTPUT}" \
  --phases "${CONTINUUM_PHASES:-vanilla_vllm,program_fcfs,static_ttl,adaptive_ttl}" \
  --program-count "${CONTINUUM_PROGRAM_COUNT:-24}" \
  --turns "${CONTINUUM_TURNS:-10}" \
  --arrival-rate-jps "${CONTINUUM_ARRIVAL_RATE_JPS:-2.0}" \
  --tool-mean-ms "${CONTINUUM_TOOL_MEAN_MS:-100.0}" \
  --tool-cv "${CONTINUUM_TOOL_CV:-0.8}" \
  --base-prompt-tokens "${CONTINUUM_BASE_PROMPT_TOKENS:-1024}" \
  --turn-prompt-tokens "${CONTINUUM_TURN_PROMPT_TOKENS:-24}" \
  --output-tokens "${CONTINUUM_OUTPUT_TOKENS:-16}" \
  --max-model-len "${CONTINUUM_MAX_MODEL_LEN:-2048}" \
  --max-num-seqs "${CONTINUUM_MAX_NUM_SEQS:-4}" \
  --max-num-batched-tokens "${CONTINUUM_MAX_NUM_BATCHED_TOKENS:-4096}" \
  --num-gpu-blocks-override "${CONTINUUM_GPU_BLOCKS:-512}" \
  --gpu-memory-utilization "${CONTINUUM_GPU_MEMORY_UTILIZATION:-0.75}" \
  --kv-offloading-size "${CONTINUUM_KV_OFFLOADING_SIZE:-8.0}" \
  --load-format "${CONTINUUM_LOAD_FORMAT:-auto}" \
  --static-ttl-mode "${CONTINUUM_STATIC_TTL_MODE:-fixed}" \
  --static-ttl-ms "${CONTINUUM_STATIC_TTL_MS:-150.0}" \
  --history-threshold "${CONTINUUM_HISTORY_THRESHOLD:-100}" \
  --history-window "${CONTINUUM_HISTORY_WINDOW:-2048}" \
  --warmup-program-count "${CONTINUUM_WARMUP_PROGRAM_COUNT:-200}" \
  --warmup-seed "${CONTINUUM_WARMUP_SEED:-100000}" \
  --queue-wait-calibration-program-count "${CONTINUUM_QUEUE_WAIT_CALIBRATION_PROGRAM_COUNT:-24}" \
  --queue-wait-calibration-seed "${CONTINUUM_QUEUE_WAIT_CALIBRATION_SEED:-200000}" \
  --pin-headroom-fraction "${CONTINUUM_PIN_HEADROOM_FRACTION:-0.0}" \
  --min-natural-prefix-eviction-probability "${CONTINUUM_MIN_NATURAL_PREFIX_EVICTION_PROBABILITY:-0.5}" \
  --max-ttl-ms "${CONTINUUM_MAX_TTL_MS:-2000.0}" \
  --prefill-ms-per-token "${CONTINUUM_PREFILL_MS_PER_TOKEN:-0}" \
  --prefill-profile-tokens "${CONTINUUM_PREFILL_PROFILE_TOKENS:-256,512,1024,1536,2048}" \
  --prefill-profile-warmup-runs "${CONTINUUM_PREFILL_PROFILE_WARMUP_RUNS:-1}" \
  --prefill-profile-repeats "${CONTINUUM_PREFILL_PROFILE_REPEATS:-3}" \
  --offload-reload-cost-source "${CONTINUUM_OFFLOAD_RELOAD_COST_SOURCE:-native_reference}" \
  --native-reload-cost-multiplier "${CONTINUUM_NATIVE_RELOAD_COST_MULTIPLIER:-1.0}" \
  --seed "${CONTINUUM_SEED:-0}"
