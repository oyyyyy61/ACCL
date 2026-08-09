#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT_DIR="${3:-$accl_output_root/continuum_static_sweep_v3}"

IFS=',' read -r -a TTL_VALUES <<< "${CONTINUUM_STATIC_SWEEP_MS:-0,25,50,75,100,150,200,300}"
IFS=',' read -r -a SEED_VALUES <<< "${CONTINUUM_STATIC_SWEEP_SEEDS:-0,1,2}"

mkdir -p "${OUTPUT_DIR}"
for ttl_ms in "${TTL_VALUES[@]}"; do
  for seed in "${SEED_VALUES[@]}"; do
    output="${OUTPUT_DIR}/ttl${ttl_ms}_seed${seed}.json"
    if [[ "${CONTINUUM_STATIC_SWEEP_DRY_RUN:-0}" == "1" ]]; then
      echo "TTL_MS=${ttl_ms} seed=${seed} output=${output}"
      continue
    fi
    if [[ "${CONTINUUM_STATIC_SWEEP_RESUME:-1}" == "1" ]] && \
      jq -e --argjson ttl "${ttl_ms}" '
        .schema_version == "continuum_ttl_reproduction_v3" and
        .diagnostics_schema_version == "continuum_diagnostics_v1" and
        .ttl_policy_version == "continuum_ttl_v3_natural_retention_bypass" and
        .measurement_protocol_version == "continuum_calibration_first_prefill_v2" and
        .config.static_ttl_mode == "fixed" and
        .config.static_ttl_ms == $ttl and
        ([.phases[].name] == ["program_fcfs", "static_ttl"])
      ' "${output}" >/dev/null 2>&1; then
      echo "SKIP completed TTL_MS=${ttl_ms} seed=${seed}"
      continue
    fi
    log="${output%.json}.log"
    echo "RUN TTL_MS=${ttl_ms} seed=${seed} log=${log}"
    set +e
    CONTINUUM_PHASES="program_fcfs,static_ttl" \
    CONTINUUM_STATIC_TTL_MODE=fixed \
    CONTINUUM_STATIC_TTL_MS="${ttl_ms}" \
    CONTINUUM_SEED="${seed}" \
    CONTINUUM_WARMUP_PROGRAM_COUNT=0 \
    CONTINUUM_QUEUE_WAIT_CALIBRATION_PROGRAM_COUNT=0 \
      bash "${SCRIPT_DIR}/run_continuum_reproduction.sh" \
        "${MODEL}" "${DATA_DIR}" "${output}" 2>&1 | tee "${log}"
    status=${PIPESTATUS[0]}
    set -e
    if [[ ${status} -ne 0 ]]; then
      echo "FAILED TTL_MS=${ttl_ms} seed=${seed} log=${log}" >&2
      exit "${status}"
    fi
  done
done
