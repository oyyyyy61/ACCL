#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 2 ]]; then
  echo "usage: $0 [start-cell [end-cell]]" >&2
  exit 2
fi

start_cell=${1:-1}
end_cell=${2:-2}
if [[ ! "$start_cell" =~ ^[12]$ ]]; then
  echo "start-cell must be 1 or 2" >&2
  exit 2
fi
if [[ ! "$end_cell" =~ ^[12]$ ]] || ((end_cell < start_cell)); then
  echo "end-cell must be in [start-cell, 2]" >&2
  exit 2
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/accl_env.sh"
accl_require_runtime

output_root=${P4AC_OUTPUT_ROOT:-"$repo_root/runs/p4ac_capacity_matched_c512_c2"}
manifest=${P4AC_MANIFEST:-"$project_root/configs/runtime/p4ac_capacity_matched_c512_c2.json"}
runner="$project_root/src/ml_ttl/p4z_odr_topk_online_value.py"
mcp_script=${P4AC_MCP_SCRIPT:-"$project_root/tools/p4ab_frozen_mcp.py"}
external_mcp=${P4AC_EXTERNAL_MCP:-0}
workload_profile=${P4AC_WORKLOAD_PROFILE:-p4ab-heldout-branching-pressure-v1-c512}
matrix_id=${P4AC_MATRIX_ID:-p4ab_accl_capacity_matched_c512_dev_c2_v1}
capacity=${P4AC_CAPACITY:-512}
repeat_id=${P4AC_REPEAT_ID:-C2}
reverse_order=${P4AC_REVERSE_ORDER:-0}
if [[ "$reverse_order" == 1 ]]; then
  order_id="accl-v5-adaptive-headroom-criticality-capacity-matched-c768>accl-v5-adaptive-headroom-c768"
  positions=(1 2)
  modes=(
    accl-v5-adaptive-headroom-criticality-capacity-matched-c768
    accl-v5-adaptive-headroom-c768
  )
elif [[ "$reverse_order" == 0 ]]; then
  order_id="accl-v5-adaptive-headroom-c768>accl-v5-adaptive-headroom-criticality-capacity-matched-c768"
  positions=(1 2)
  modes=(
    accl-v5-adaptive-headroom-c768
    accl-v5-adaptive-headroom-criticality-capacity-matched-c768
  )
else
  echo "P4AC_REVERSE_ORDER must be 0 or 1" >&2
  exit 2
fi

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
  echo "development manifest is missing: $manifest" >&2
  exit 1
fi

mcp_log="$log_root/frozen_mcp.log"
if [[ "$external_mcp" == 1 ]]; then
  if ! curl -sS --max-time 2 -o /dev/null http://127.0.0.1:18765/mcp; then
    echo "external frozen MCP is not reachable" >&2
    exit 1
  fi
else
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
fi

for ((index = start_cell - 1; index < end_cell; index++)); do
  arm_position=${positions[$index]}
  mode=${modes[$index]}
  cell_key="${repeat_id}_p${arm_position}_${mode}"
  server_log="$log_root/${cell_key}_server.log"
  runner_log="$log_root/${cell_key}_runner.log"
  gpu_sample_log="$log_root/${cell_key}_gpu_samples.csv"

  echo "cell_start repeat=$repeat_id position=$arm_position mode=$mode"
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
    echo "cell_failed repeat=$repeat_id mode=$mode" >&2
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
  echo "cell_complete repeat=$repeat_id mode=$mode"
done

echo "capacity_matched_canary_segment_complete start_cell=$start_cell end_cell=$end_cell"
