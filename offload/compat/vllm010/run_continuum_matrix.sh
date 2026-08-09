#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT_DIR="${3:-$accl_output_root/continuum_matrix_v3}"

IFS=',' read -r -a JPS_VALUES <<< "${CONTINUUM_MATRIX_JPS:-2,5,10}"
IFS=',' read -r -a BLOCK_VALUES <<< "${CONTINUUM_MATRIX_GPU_BLOCKS:-256,512}"
IFS=',' read -r -a SEED_VALUES <<< "${CONTINUUM_MATRIX_SEEDS:-0,1,2}"

mkdir -p "${OUTPUT_DIR}"
for jps in "${JPS_VALUES[@]}"; do
  for blocks in "${BLOCK_VALUES[@]}"; do
    for seed in "${SEED_VALUES[@]}"; do
      output="${OUTPUT_DIR}/jps${jps}_blocks${blocks}_seed${seed}.json"
      if [[ "${CONTINUUM_MATRIX_DRY_RUN:-0}" == "1" ]]; then
        echo "JPS=${jps} blocks=${blocks} seed=${seed} output=${output}"
        continue
      fi
      if [[ "${CONTINUUM_MATRIX_RESUME:-1}" == "1" ]] && \
        jq -e '
          .schema_version == "continuum_ttl_reproduction_v3" and
          .diagnostics_schema_version == "continuum_diagnostics_v1" and
          .ttl_policy_version == "continuum_ttl_v3_natural_retention_bypass" and
          .measurement_protocol_version == "continuum_calibration_first_prefill_v2" and
          ([.phases[].name] == [
            "vanilla_vllm",
            "program_fcfs",
            "static_ttl",
            "adaptive_ttl"
          ])
        ' "${output}" >/dev/null 2>&1; then
        echo "SKIP completed JPS=${jps} blocks=${blocks} seed=${seed}"
        continue
      fi
      log="${output%.json}.log"
      echo "RUN JPS=${jps} blocks=${blocks} seed=${seed} log=${log}"
      set +e
      CONTINUUM_ARRIVAL_RATE_JPS="${jps}" \
      CONTINUUM_GPU_BLOCKS="${blocks}" \
      CONTINUUM_SEED="${seed}" \
      CONTINUUM_WARMUP_SEED="$((100000 + seed))" \
      CONTINUUM_QUEUE_WAIT_CALIBRATION_SEED="$((200000 + seed))" \
        bash "${SCRIPT_DIR}/run_continuum_reproduction.sh" \
          "${MODEL}" "${DATA_DIR}" "${output}" 2>&1 | tee "${log}"
      status=${PIPESTATUS[0]}
      set -e
      if [[ ${status} -ne 0 ]]; then
        echo "FAILED JPS=${jps} blocks=${blocks} seed=${seed} log=${log}" >&2
        exit "${status}"
      fi
    done
  done
done
