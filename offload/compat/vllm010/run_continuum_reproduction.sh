#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT="${3:-$accl_output_root/continuum_vllm010_qwen3_8b_agentrix.json}"
ENV_DIR="${VLLM010_ENV_DIR:-$accl_deps_root/vllm010}"
PYTHONPATH_DIR="${VLLM010_PYTHONPATH_DIR:-$accl_deps_root/vllm010-pythonpath}"
PYTHON="${VLLM010_PYTHON:-${ACCL_VLLM_PYTHON:-$ENV_DIR/bin/python}}"
PROJECT_ROOT="$accl_repo_root"

if [[ "${OUTPUT}" != /* ]]; then
  OUTPUT="${PROJECT_ROOT}/${OUTPUT}"
fi
HISTORY_INPUT="${CONTINUUM_HISTORY_INPUT:-}"
HISTORY_OUTPUT="${CONTINUUM_HISTORY_OUTPUT:-${OUTPUT%.json}_history.json}"

cd "${PROJECT_ROOT}"
ARGS=(
  -m offload.benchmarks.continuum_ttl_benchmark
  --model "${MODEL}"
  --data-dir "${DATA_DIR}"
  --dataset-kind "${CONTINUUM_DATASET_KIND:-agencybench}"
  --output "${OUTPUT}"
  --phases "${CONTINUUM_PHASES:-vanilla_vllm,program_fcfs,static_ttl,adaptive_ttl}"
  --program-count "${CONTINUUM_PROGRAM_COUNT:-24}"
  --turns "${CONTINUUM_TURNS:-10}"
  --arrival-rate-jps "${CONTINUUM_ARRIVAL_RATE_JPS:-2.0}"
  --tool-mean-ms "${CONTINUUM_TOOL_MEAN_MS:-100.0}"
  --tool-cv "${CONTINUUM_TOOL_CV:-0.8}"
  --base-prompt-tokens "${CONTINUUM_BASE_PROMPT_TOKENS:-1024}"
  --turn-prompt-tokens "${CONTINUUM_TURN_PROMPT_TOKENS:-24}"
  --output-tokens "${CONTINUUM_OUTPUT_TOKENS:-16}"
  --max-model-len "${CONTINUUM_MAX_MODEL_LEN:-2048}"
  --max-num-seqs "${CONTINUUM_MAX_NUM_SEQS:-4}"
  --max-num-batched-tokens "${CONTINUUM_MAX_NUM_BATCHED_TOKENS:-4096}"
  --num-gpu-blocks-override "${CONTINUUM_GPU_BLOCKS:-512}"
  --gpu-memory-utilization "${VLLM010_GPU_MEMORY_UTILIZATION:-0.75}"
  --load-format "${VLLM010_LOAD_FORMAT:-auto}"
  --static-ttl-mode "${CONTINUUM_STATIC_TTL_MODE:-cost_model}"
  --static-ttl-ms "${CONTINUUM_STATIC_TTL_MS:-150.0}"
  --static-ttl-reference-tokens "${CONTINUUM_STATIC_TTL_REFERENCE_TOKENS:-0}"
  --history-threshold "${CONTINUUM_HISTORY_THRESHOLD:-100}"
  --history-window "${CONTINUUM_HISTORY_WINDOW:-2048}"
  --warmup-program-count "${CONTINUUM_WARMUP_PROGRAM_COUNT:-200}"
  --warmup-seed "${CONTINUUM_WARMUP_SEED:-100000}"
  --queue-wait-calibration-program-count "${CONTINUUM_QUEUE_WAIT_CALIBRATION_PROGRAM_COUNT:-24}"
  --queue-wait-calibration-seed "${CONTINUUM_QUEUE_WAIT_CALIBRATION_SEED:-200000}"
  --pin-headroom-fraction "${CONTINUUM_PIN_HEADROOM_FRACTION:-0.0}"
  --min-natural-prefix-eviction-probability "${CONTINUUM_MIN_NATURAL_PREFIX_EVICTION_PROBABILITY:-0.5}"
  --max-ttl-ms "${CONTINUUM_MAX_TTL_MS:-2000.0}"
  --prefill-profile-tokens "${CONTINUUM_PREFILL_PROFILE_TOKENS:-256,512,1024,1536,2048}"
  --prefill-profile-fit "${CONTINUUM_PREFILL_PROFILE_FIT:-quadratic}"
  --prefill-profile-warmup-runs "${CONTINUUM_PREFILL_PROFILE_WARMUP_RUNS:-1}"
  --prefill-profile-repeats "${CONTINUUM_PREFILL_PROFILE_REPEATS:-3}"
  --seed "${CONTINUUM_SEED:-0}"
)
if [[ -n "${HISTORY_INPUT}" ]]; then
  ARGS+=(--history-input "${HISTORY_INPUT}")
fi
if [[ -n "${HISTORY_OUTPUT}" ]]; then
  ARGS+=(--history-output "${HISTORY_OUTPUT}")
fi

PYTHONPATH="${PYTHONPATH_DIR}:${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}" VLLM_USE_V1=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn OFFLOAD_VLLM_SOURCE=environment \
  "${PYTHON}" "${ARGS[@]}"
