#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT_DIR="${3:-$accl_output_root/continuum_calibration_first_v3}"

IFS=',' read -r -a PROFILES <<< "${CONTINUUM_DIAGNOSTIC_PROFILES:-historical,pressure}"
IFS=',' read -r -a SEEDS <<< "${CONTINUUM_DIAGNOSTIC_SEEDS:-0,1,2}"

mkdir -p "${OUTPUT_DIR}"
for profile in "${PROFILES[@]}"; do
  case "${profile}" in
    historical)
      program_count=12
      jps=10
      blocks=256
      base_tokens=512
      max_model_len=1024
      tool_mean_ms=30
      profile_tokens="256,512,1008"
      ;;
    pressure)
      program_count=24
      jps=5
      blocks=256
      base_tokens=1024
      max_model_len=2048
      tool_mean_ms=100
      profile_tokens="256,512,1024,1536,2032"
      ;;
    *)
      echo "Unknown diagnostic profile: ${profile}" >&2
      exit 2
      ;;
  esac

  for seed in "${SEEDS[@]}"; do
    output="${OUTPUT_DIR}/${profile}_seed${seed}.json"
    if (( seed % 2 == 0 )); then
      phase_order="program_fcfs,adaptive_ttl"
    else
      phase_order="adaptive_ttl,program_fcfs"
    fi
    if [[ "${CONTINUUM_DIAGNOSTIC_DRY_RUN:-0}" == "1" ]]; then
      echo "profile=${profile} seed=${seed} phases=${phase_order} output=${output}"
      continue
    fi
    if [[ "${CONTINUUM_DIAGNOSTIC_RESUME:-1}" == "1" ]] && \
      jq -e '
        .schema_version == "continuum_ttl_reproduction_v3" and
        .diagnostics_schema_version == "continuum_diagnostics_v1" and
        .ttl_policy_version == "continuum_ttl_v3_natural_retention_bypass" and
        .measurement_protocol_version == "continuum_calibration_first_prefill_v2" and
        (([.phases[].name] | sort) == ["adaptive_ttl", "program_fcfs"])
      ' "${output}" >/dev/null 2>&1; then
      echo "SKIP completed profile=${profile} seed=${seed}"
      continue
    fi

    log="${output%.json}.log"
    echo "RUN profile=${profile} seed=${seed} phases=${phase_order} log=${log}"
    set +e
    CONTINUUM_PHASES="${phase_order}" \
    CONTINUUM_PROGRAM_COUNT="${program_count}" \
    CONTINUUM_ARRIVAL_RATE_JPS="${jps}" \
    CONTINUUM_GPU_BLOCKS="${blocks}" \
    CONTINUUM_BASE_PROMPT_TOKENS="${base_tokens}" \
    CONTINUUM_MAX_MODEL_LEN="${max_model_len}" \
    CONTINUUM_TOOL_MEAN_MS="${tool_mean_ms}" \
    CONTINUUM_PREFILL_PROFILE_TOKENS="${profile_tokens}" \
    CONTINUUM_SEED="${seed}" \
    CONTINUUM_WARMUP_SEED="$((100000 + seed))" \
    CONTINUUM_QUEUE_WAIT_CALIBRATION_SEED="$((200000 + seed))" \
      bash "${SCRIPT_DIR}/run_continuum_reproduction.sh" \
        "${MODEL}" "${DATA_DIR}" "${output}" 2>&1 | tee "${log}"
    status=${PIPESTATUS[0]}
    set -e
    if [[ ${status} -ne 0 ]]; then
      echo "FAILED profile=${profile} seed=${seed} log=${log}" >&2
      exit "${status}"
    fi
  done
done
