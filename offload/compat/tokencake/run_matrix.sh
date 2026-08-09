#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../accl_paths.sh"

MODEL="${1:-$accl_model_path}"
DATA_DIR="${2:-$accl_data_root}"
OUTPUT_DIR="${3:-$accl_output_root/tokencake_matrix}"
PYTHON="${TOKENCAKE_PYTHON:-$accl_vllm_python}"

IFS=',' read -r -a SEEDS <<< "${TOKENCAKE_MATRIX_SEEDS:-0,1,2}"
mkdir -p "${OUTPUT_DIR}"

for seed in "${SEEDS[@]}"; do
  output="${OUTPUT_DIR}/seed${seed}.json"
  if [[ "${TOKENCAKE_MATRIX_RESUME:-1}" == "1" ]] && \
    jq -e '
      .schema_version == "tokencake_reproduction_v1" and
      .guardrail.valid == true and
      ([.phases[].name] == [
        "baseline_vllm",
        "tokencake_time",
        "tokencake_reservation_only",
        "tokencake_priority_only",
        "tokencake_space",
        "tokencake_full"
      ])
    ' "${output}" >/dev/null 2>&1; then
    echo "SKIP completed seed=${seed}"
    continue
  fi
  echo "RUN seed=${seed} output=${output}"
  TOKENCAKE_SEED="${seed}" \
    bash "${SCRIPT_DIR}/run_reproduction.sh" \
      "${MODEL}" "${DATA_DIR}" "${output}"
done

PYTHONPATH="$accl_repo_root${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" \
  -m offload.benchmarks.tokencake.aggregate \
  --output "${OUTPUT_DIR}/aggregate.json" \
  "${OUTPUT_DIR}"/seed*.json
