#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: $0 {established|tight} [start-cell [end-cell]]" >&2
  exit 2
fi

level=$1
start_cell=${2:-1}
end_cell=${3:-16}
case "$level" in
  established)
    capacity=512
    workload_profile=p4ab-heldout-branching-pressure-v1-c512
    matrix_id=p4ab_four_arm_c512_q1_q4_v1
    ;;
  tight)
    capacity=480
    workload_profile=p4ab-heldout-branching-pressure-v1-c480
    matrix_id=p4ab_four_arm_c480_q1_q4_v1
    ;;
  *)
    echo "level must be established or tight" >&2
    exit 2
    ;;
esac
if [[ ! "$start_cell" =~ ^([1-9]|1[0-6])$ ]]; then
  echo "start-cell must be in [1, 16]" >&2
  exit 2
fi
if [[ ! "$end_cell" =~ ^([1-9]|1[0-6])$ ]] || ((end_cell < start_cell)); then
  echo "end-cell must be in [start-cell, 16]" >&2
  exit 2
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/accl_env.sh"
accl_require_runtime

output_root=${P4AB_OUTPUT_ROOT:-"$repo_root/runs/p4ab_branching_pressure_${level}"}
manifest=${P4AB_MANIFEST:-"$project_root/configs/runtime/p4ab_branching_pressure_${level}_matrix.json"}
summary_output=${P4AB_SUMMARY_OUTPUT:-"$output_root/summary.json"}
runner="$project_root/src/ml_ttl/p4z_odr_topk_online_value.py"
mcp_script="$project_root/tools/p4ab_frozen_mcp.py"

repeats=(Q1 Q1 Q1 Q1 Q2 Q2 Q2 Q2 Q3 Q3 Q3 Q3 Q4 Q4 Q4 Q4)
positions=(1 2 3 4 1 2 3 4 1 2 3 4 1 2 3 4)
modes=(
  accl-v5-adaptive-headroom-c768
  accl-v5-adaptive-headroom-criticality-blind-c768
  fixed-observe-c768
  continuum-v6-adaptive-c768
  accl-v5-adaptive-headroom-criticality-blind-c768
  fixed-observe-c768
  continuum-v6-adaptive-c768
  accl-v5-adaptive-headroom-c768
  fixed-observe-c768
  continuum-v6-adaptive-c768
  accl-v5-adaptive-headroom-c768
  accl-v5-adaptive-headroom-criticality-blind-c768
  continuum-v6-adaptive-c768
  accl-v5-adaptive-headroom-c768
  accl-v5-adaptive-headroom-criticality-blind-c768
  fixed-observe-c768
)
orders=(
  "accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768"
  "accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768"
  "accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768"
  "accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768"
  "accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768"
  "accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768"
  "accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768"
  "accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768"
  "fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768"
  "fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768"
  "fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768"
  "fixed-observe-c768>continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768"
  "continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768"
  "continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768"
  "continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768"
  "continuum-v6-adaptive-c768>accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-blind-c768>fixed-observe-c768"
)

log_root="$output_root/server_logs"
mkdir -p "$log_root"
server_pid=
mcp_pid=
gpu_sampler_pid=

stop_gpu_sampler() {
  if [[ -n "$gpu_sampler_pid" ]] && kill -0 "$gpu_sampler_pid" 2>/dev/null; then
    kill -TERM "$gpu_sampler_pid" 2>/dev/null || true
  fi
  if [[ -n "$gpu_sampler_pid" ]]; then
    wait "$gpu_sampler_pid" 2>/dev/null || true
  fi
  gpu_sampler_pid=
}

stop_server() {
  if [[ -z "$server_pid" ]]; then
    return
  fi
  if kill -0 "$server_pid" 2>/dev/null; then
    kill -INT -- "-$server_pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "$server_pid" 2>/dev/null; then
        break
      fi
      sleep 1
    done
  fi
  if kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM -- "-$server_pid" 2>/dev/null || true
  fi
  wait "$server_pid" 2>/dev/null || true
  server_pid=
}

stop_mcp() {
  if [[ -n "$mcp_pid" ]] && kill -0 "$mcp_pid" 2>/dev/null; then
    kill -TERM "$mcp_pid" 2>/dev/null || true
  fi
  if [[ -n "$mcp_pid" ]]; then
    wait "$mcp_pid" 2>/dev/null || true
  fi
  mcp_pid=
}

cleanup() {
  stop_gpu_sampler
  stop_server
  stop_mcp
}
trap cleanup EXIT INT TERM

if [[ ! -f "$manifest" ]]; then
  echo "matrix manifest is missing: $manifest" >&2
  exit 1
fi

mcp_log="$log_root/frozen_mcp.log"
/usr/bin/env PYTHONNOUSERSITE=1 "$odr_python" "$mcp_script" >"$mcp_log" 2>&1 &
mcp_pid=$!
for _ in $(seq 1 30); do
  if curl -sS --max-time 1 -o /dev/null http://127.0.0.1:18765/mcp; then
    break
  fi
  if ! kill -0 "$mcp_pid" 2>/dev/null; then
    tail -n 80 "$mcp_log" >&2
    exit 1
  fi
  sleep 1
done
if ! kill -0 "$mcp_pid" 2>/dev/null; then
  echo "frozen MCP failed readiness" >&2
  exit 1
fi

for ((index = start_cell - 1; index < end_cell; index++)); do
  repeat_id=${repeats[$index]}
  arm_position=${positions[$index]}
  mode=${modes[$index]}
  order_id=${orders[$index]}
  cell_key="${repeat_id}_p${arm_position}_${mode}"
  server_log="$log_root/${cell_key}_server.log"
  runner_log="$log_root/${cell_key}_runner.log"
  gpu_sample_log="$log_root/${cell_key}_gpu_samples.csv"

  echo "cell_start level=$level repeat=$repeat_id position=$arm_position mode=$mode"
  setsid /usr/bin/env \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    PYTHONPATH="$server_pythonpath" \
    "$vllm_python" -m vllm.entrypoints.openai.api_server \
    --model "$model_path" \
    --served-model-name qwen3-8b \
    --host "$server_host" \
    --port "$server_port" \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.82 \
    --num-gpu-blocks-override "$capacity" \
    --enforce-eager \
    --enable-prefix-caching \
    --disable-hybrid-kv-cache-manager \
    --generation-config vllm \
    --scheduling-policy priority \
    --scheduler-cls offload.integrations.vllm_current_continuum.CurrentVLLMContinuumScheduler \
    --middleware ml_ttl.accl_control_middleware.accl_control_middleware \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --reasoning-parser qwen3 \
    --structured-outputs-config.backend xgrammar \
    --enable-prompt-tokens-details \
    --trust-remote-code \
    >"$server_log" 2>&1 &
  server_pid=$!

  ready=0
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 1 "$server_url/health" >/dev/null; then
      ready=1
      break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      tail -n 80 "$server_log" >&2
      exit 1
    fi
    sleep 1
  done
  if [[ $ready -ne 1 ]]; then
    echo "server health timeout: $server_log" >&2
    exit 1
  fi

  nvidia-smi \
    --id="$gpu_id" \
    --query-gpu=timestamp,utilization.gpu,power.draw,memory.used \
    --format=csv,noheader,nounits \
    --loop-ms=200 \
    >"$gpu_sample_log" 2>&1 &
  gpu_sampler_pid=$!

  set +e
  /usr/bin/env \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH="$runner_pythonpath" \
    "$odr_python" "$runner" \
    --workload-profile "$workload_profile" \
    --server-url "$server_url" \
    --output-root "$output_root" \
    --mode "$mode" \
    --repeat-block-id "$repeat_id" \
    --matrix-manifest-input "$manifest" \
    --matrix-id "$matrix_id" \
    --arm-position "$arm_position" \
    --order-id "$order_id" \
    --execute \
    2>&1 | tee "$runner_log"
  runner_status=${PIPESTATUS[0]}
  set -e

  stop_gpu_sampler
  stop_server
  if [[ $runner_status -ne 0 ]]; then
    echo "cell_failed level=$level repeat=$repeat_id mode=$mode" >&2
    exit "$runner_status"
  fi

  gpu_clear=0
  for _ in $(seq 1 60); do
    used_mib=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [[ "$used_mib" =~ ^[0-9]+$ ]] && ((used_mib < 1024)); then
      gpu_clear=1
      break
    fi
    sleep 1
  done
  if [[ $gpu_clear -ne 1 ]]; then
    echo "GPU did not return to fresh-server baseline after $cell_key" >&2
    exit 1
  fi
  echo "cell_complete level=$level repeat=$repeat_id mode=$mode"
done

if [[ $start_cell -eq 1 && $end_cell -eq 16 ]]; then
  /usr/bin/env \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH="$runner_pythonpath" \
    "$odr_python" -m ml_ttl.p4ab_branching_pressure_summary \
    --results-root "$output_root" \
    --matrix-manifest "$manifest" \
    --output "$summary_output"
  echo "matrix_complete level=$level matrix_id=$matrix_id"
else
  echo "matrix_segment_complete level=$level start_cell=$start_cell end_cell=$end_cell"
fi
