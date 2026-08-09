#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT_ROOT="${3:-$accl_output_root/reproduction_headroom_full_20260723}"
PROJECT_ROOT="$accl_repo_root"
OFFLOAD_ROOT="$accl_offload_root"
PYTHON="${HEADROOM_PYTHON:-$accl_vllm_python}"
TOK_DIR="${OUTPUT_ROOT}/tokencake"
CON_DIR="${OUTPUT_ROOT}/continuum"
CONTINUUM_KV_OFFLOADING_SIZE_GIB="${HEADROOM_CONTINUUM_KV_OFFLOADING_SIZE_GIB:-3.0}"

mkdir -p "${TOK_DIR}" "${CON_DIR}"

run_tokencake() {
  local blocks="$1" shared="$2" tool_ms="$3" seed="$4"
  local stem="blocks${blocks}_shared${shared}_tool${tool_ms}_seed${seed}"
  local output="${TOK_DIR}/${stem}.json"
  local log="${TOK_DIR}/${stem}.log"
  if [[ "${HEADROOM_RESUME:-1}" == "1" ]] && jq -e '
    .schema_version == "tokencake_reproduction_v1" and
    .guardrail.valid == true and
    .config.oracle_scheduler_matched == true and
    ([.phases[].name] == [
      "baseline_vllm", "tokencake_time", "oracle_keep",
      "oracle_prefetch", "oracle_lifecycle"
    ])
  ' "${output}" >/dev/null 2>&1; then
    echo "SKIP tokencake ${stem}"
    return
  fi
  echo "RUN tokencake ${stem}"
  set +e
  TOKENCAKE_PHASES="baseline_vllm,tokencake_time,oracle_keep,oracle_prefetch,oracle_lifecycle" \
  TOKENCAKE_WORKFLOW_COUNT=8 \
  TOKENCAKE_SAMPLE_INDEX="$((seed * 8))" \
  TOKENCAKE_SHARED_TOKENS="${shared}" \
  TOKENCAKE_TOOL_MEAN_MS="${tool_ms}" \
  TOKENCAKE_TOOL_CV=0.8 \
  TOKENCAKE_GPU_BLOCKS="${blocks}" \
  TOKENCAKE_MAX_MODEL_LEN=1024 \
  TOKENCAKE_MAX_NUM_SEQS=4 \
  TOKENCAKE_BATCH_SIZE=2 \
  TOKENCAKE_OUTPUT_TOKENS=8 \
  TOKENCAKE_AUDIT_LOGPROBS=2 \
  TOKENCAKE_OUTPUT_MARGIN_TOLERANCE=0.125 \
  TOKENCAKE_D2H_MS_PER_BLOCK=5.8 \
  TOKENCAKE_H2D_MS_PER_BLOCK=0.75 \
  TOKENCAKE_ORACLE_TTL_SLACK_MS=25 \
  TOKENCAKE_ALLOW_ZERO_TIME_OFFLOAD=1 \
  TOKENCAKE_SEED="${seed}" \
    bash "${OFFLOAD_ROOT}/compat/tokencake/run_reproduction.sh" \
      "${MODEL}" "${DATA_DIR}" "${output}" 2>&1 | tee "${log}"
  local status="${PIPESTATUS[0]}"
  set -e
  if [[ "${status}" -ne 0 ]]; then
    echo "FAILED tokencake ${stem}; see ${log}" >&2
    exit "${status}"
  fi
}

run_continuum() {
  local blocks="$1" jps="$2" multiplier="$3" seed="$4"
  local programs="${5:-16}" turns="${6:-6}" label="${7:-matrix}"
  local stem="${label}_blocks${blocks}_jps${jps}_cost${multiplier}_seed${seed}"
  local output="${CON_DIR}/${stem}.json"
  local log="${CON_DIR}/${stem}.log"
  if [[ "${HEADROOM_RESUME:-1}" == "1" ]] && jq -e \
    --argjson expected_kv_offloading_size "${CONTINUUM_KV_OFFLOADING_SIZE_GIB}" '
    .schema_version == "continuum_ttl_reproduction_v3" and
    .config.kv_offloading_size == $expected_kv_offloading_size and
    .methodology.cpu_kv_offload_pin_memory == false and
    .calibration.native_reload.available == true and
    ([.phases[].name] == [
      "program_fcfs", "program_fcfs_offload",
      "static_ttl_offload", "adaptive_ttl_offload"
    ])
  ' "${output}" >/dev/null 2>&1; then
    echo "SKIP continuum ${stem}"
    return
  fi
  echo "RUN continuum ${stem}"
  set +e
  CONTINUUM_PHASES="program_fcfs,program_fcfs_offload,static_ttl_offload,adaptive_ttl_offload" \
  CONTINUUM_PROGRAM_COUNT="${programs}" \
  CONTINUUM_TURNS="${turns}" \
  CONTINUUM_ARRIVAL_RATE_JPS="${jps}" \
  CONTINUUM_TOOL_MEAN_MS=100 \
  CONTINUUM_TOOL_CV=0.8 \
  CONTINUUM_BASE_PROMPT_TOKENS=512 \
  CONTINUUM_TURN_PROMPT_TOKENS=24 \
  CONTINUUM_OUTPUT_TOKENS=8 \
  CONTINUUM_MAX_MODEL_LEN=1024 \
  CONTINUUM_MAX_NUM_SEQS=4 \
  CONTINUUM_MAX_NUM_BATCHED_TOKENS=4096 \
  CONTINUUM_GPU_BLOCKS="${blocks}" \
  CONTINUUM_GPU_MEMORY_UTILIZATION=0.82 \
  CONTINUUM_KV_OFFLOADING_SIZE="${CONTINUUM_KV_OFFLOADING_SIZE_GIB}" \
  CONTINUUM_STATIC_TTL_MODE=fixed \
  CONTINUUM_STATIC_TTL_MS=150 \
  CONTINUUM_HISTORY_THRESHOLD=2 \
  CONTINUUM_HISTORY_WINDOW=512 \
  CONTINUUM_WARMUP_PROGRAM_COUNT=64 \
  CONTINUUM_WARMUP_SEED="$((100000 + seed))" \
  CONTINUUM_QUEUE_WAIT_CALIBRATION_PROGRAM_COUNT=16 \
  CONTINUUM_QUEUE_WAIT_CALIBRATION_SEED="$((200000 + seed))" \
  CONTINUUM_MIN_NATURAL_PREFIX_EVICTION_PROBABILITY=0 \
  CONTINUUM_MAX_TTL_MS=1000 \
  CONTINUUM_PREFILL_MS_PER_TOKEN=0.1 \
  CONTINUUM_OFFLOAD_RELOAD_COST_SOURCE=native_reference \
  CONTINUUM_NATIVE_RELOAD_COST_MULTIPLIER="${multiplier}" \
  CONTINUUM_SEED="${seed}" \
  VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 \
    bash "${OFFLOAD_ROOT}/compat/current/run_continuum_reproduction.sh" \
      "${MODEL}" "${DATA_DIR}" "${output}" 2>&1 | tee "${log}"
  local status="${PIPESTATUS[0]}"
  set -e
  if [[ "${status}" -ne 0 ]]; then
    echo "FAILED continuum ${stem}; see ${log}" >&2
    exit "${status}"
  fi
}

for blocks in 128 256; do
  for shared in 256 512; do
    for tool_ms in 100 300 1000; do
      for seed in 0 1 2; do
        run_tokencake "${blocks}" "${shared}" "${tool_ms}" "${seed}"
      done
    done
  done
done

for blocks in 128 256; do
  for jps in 4 8; do
    for multiplier in 0.5 1.0 2.0; do
      for seed in 0 1 2; do
        run_continuum "${blocks}" "${jps}" "${multiplier}" "${seed}"
      done
    done
  done
done

for seed in 0 1 2; do
  run_continuum 128 8 2.0 "${seed}" 24 8 boundary
done

cd "${PROJECT_ROOT}"
PYTHONPATH="${PROJECT_ROOT}" "${PYTHON}" \
  -m offload.benchmarks.headroom_audit.aggregate \
  --tokencake-dir "${TOK_DIR}" \
  --continuum-dir "${CON_DIR}" \
  --output "${OUTPUT_ROOT}/aggregate.json" \
  --report "${OUTPUT_ROOT}/REPORT.md"

echo "HEADROOM_AUDIT_JSON=${OUTPUT_ROOT}/aggregate.json"
echo "HEADROOM_AUDIT_REPORT=${OUTPUT_ROOT}/REPORT.md"
