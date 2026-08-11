#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 2 ]]; then
  echo "usage: $0 [start-cell [end-cell]]" >&2
  exit 2
fi

start_cell=${1:-1}
end_cell=${2:-4}
if [[ ! "$start_cell" =~ ^[1-4]$ ]]; then
  echo "start-cell must be in [1, 4]" >&2
  exit 2
fi
if [[ ! "$end_cell" =~ ^[1-4]$ ]] || ((end_cell < start_cell)); then
  echo "end-cell must be in [start-cell, 4]" >&2
  exit 2
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/accl_env.sh"
accl_require_runtime

runner_module=ml_ttl.deepresearchbench_odr_dependency_lifecycle_m1
profile_id=deepresearchbench-odr-dependency-lifecycle-m1-v1-c512
matrix_id=deepresearchbench_odr_dependency_lifecycle_c512_m1_v1
study_role=bounded_dependency_lifecycle_development
capacity=512
arrival_trace="$project_root/data/e1u/deepresearchbench_odr_formal_arrival_trace_v1.json"
output_root=${DRB_M1_OUTPUT_ROOT:-"$repo_root/runs/deepresearchbench_odr_dependency_lifecycle_c512_m1_v1"}
manifest=${DRB_M1_MANIFEST:-"$project_root/configs/runtime/deepresearchbench_odr_dependency_lifecycle_c512_m1_v1.json"}
summary_output=${DRB_M1_SUMMARY_OUTPUT:-"$output_root/summary.json"}
mcp_script="$project_root/tools/deepresearchbench_odr_formal_mcp.py"
gpu_idle_memory_limit_mib=${DRB_FORMAL_GPU_IDLE_MEMORY_LIMIT_MIB:-1024}
gpu_wait_timeout_s=${DRB_FORMAL_GPU_WAIT_TIMEOUT_S:-21600}
gpu_wait_poll_s=${DRB_FORMAL_GPU_WAIT_POLL_S:-30}

if ! command -v jq >/dev/null 2>&1; then
  echo "jq is required to read the frozen matrix manifest" >&2
  exit 1
fi
if [[ ! -f "$arrival_trace" ]]; then
  echo "frozen arrival trace is missing: $arrival_trace" >&2
  exit 1
fi
if [[ ! -f "$mcp_script" ]]; then
  echo "frozen MCP script is missing: $mcp_script" >&2
  exit 1
fi

mkdir -p "$output_root" "$(dirname "$summary_output")"
if [[ ! -f "$manifest" ]]; then
  echo "runtime manifest is missing: $manifest; run scripts/generate_manifests.sh" >&2
  exit 1
fi

if ! jq -e \
  --arg matrix_id "$matrix_id" \
  --arg profile_id "$profile_id" \
  --arg study_role "$study_role" \
  '
    .matrix_id == $matrix_id
    and .workload_profile == $profile_id
    and .study_role == $study_role
    and .powered_comparison == false
    and .planned_repeat_count == 2
    and .formal_block_ids == ["M1A", "M1B"]
    and .server_num_gpu_blocks_override == 512
    and .runtime_usable_blocks == 511
    and .workflow_administrative_deadline_s == 180
    and .slo_jct_ms == 75000
    and .brief_max_tokens == 1024
    and .brief_prompt_max_words == 400
    and .dependency_lifecycle_contract.ranking_changed == false
    and .dependency_lifecycle_contract.release_budget_changed == false
    and .dependency_lifecycle_contract.ttl_changed == false
    and .dependency_lifecycle_contract.trigger_changed == false
    and .dependency_lifecycle_contract.age_threshold_used == false
    and .execution_orders == {
      "M1A": ["current", "lifecycle"],
      "M1B": ["lifecycle", "current"]
    }
    and .public_workload.selection_split == "formal"
    and .public_workload.task_count == 24
    and .wave_contract.wave_start_offsets_ms == [0, 240000, 480000]
    and (.cells | type == "array" and length == 4)
    and ([.cells[].repeat_block_id]) == ["M1A", "M1A", "M1B", "M1B"]
    and ([.cells[].arm_position]) == [1, 2, 1, 2]
    and ([.cells[].mode]) == [
      "accl-v5-adaptive-headroom-c768",
      "accl-v5-adaptive-headroom-dependency-lifecycle-c768",
      "accl-v5-adaptive-headroom-dependency-lifecycle-c768",
      "accl-v5-adaptive-headroom-c768"
    ]
    and (
      .dependency_lifecycle_contract.enabled_by_arm[
        "accl_v5_adaptive_headroom_c768"
      ] == false
    )
    and (
      .dependency_lifecycle_contract.enabled_by_arm[
        "accl_v5_adaptive_headroom_dependency_lifecycle_c768"
      ] == true
    )
    and .adaptive_headroom_budget.max_extra_leases_per_action == 1
    and .adaptive_headroom_budget.max_extra_reclaimable_blocks_per_action == 128
    and .adaptive_headroom_budget.identical_across_arms == true
  ' "$manifest" >/dev/null; then
  echo "manifest does not satisfy the M1 current/lifecycle AB/BA contract" >&2
  exit 1
fi

gpu_waited_s=0
while true; do
  gpu_used_mib=$(nvidia-smi --id="$gpu_id" \
    --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | tr -d ' ' || true)
  compute_app_count=$(nvidia-smi --id="$gpu_id" \
    --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | awk '$1 ~ /^[0-9]+$/ { count += 1 } END { print count + 0 }' || true)
  if [[ "$gpu_used_mib" =~ ^[0-9]+$ ]] \
    && [[ "$compute_app_count" =~ ^[0-9]+$ ]] \
    && ((gpu_used_mib <= gpu_idle_memory_limit_mib)) \
    && ((compute_app_count == 0)); then
    break
  fi
  if ((gpu_waited_s >= gpu_wait_timeout_s)); then
    echo "GPU remained occupied after ${gpu_waited_s}s; M1 was not started" >&2
    exit 75
  fi
  echo "waiting_for_idle_gpu used_mib=${gpu_used_mib:-unknown} compute_apps=${compute_app_count:-unknown} waited_s=$gpu_waited_s"
  sleep "$gpu_wait_poll_s"
  gpu_waited_s=$((gpu_waited_s + gpu_wait_poll_s))
done

baseline_gpu_mib=$gpu_used_mib
gpu_clear_limit_mib=$((baseline_gpu_mib + 512))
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
  cell_tsv=$(jq -er --argjson index "$index" '
    .cells[$index]
    | [
        .repeat_block_id,
        (.arm_position | tostring),
        .mode,
        .order_id,
        .arm_key,
        .matrix_id
      ]
    | @tsv
  ' "$manifest")
  IFS=$'\t' read -r repeat_id arm_position mode order_id arm_key cell_matrix_id \
    <<<"$cell_tsv"

  cell_key="${repeat_id}_p${arm_position}_${arm_key}"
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

  nvidia-smi --id="$gpu_id" \
    --query-gpu=timestamp,utilization.gpu,power.draw,memory.used \
    --format=csv,noheader,nounits \
    --loop-ms=200 \
    >"$gpu_sample_log" 2>&1 &
  gpu_sampler_pid=$!

  set +e
  /usr/bin/env \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH="$runner_pythonpath" \
    "$odr_python" -m "$runner_module" \
    --server-url "$server_url" \
    --output-root "$output_root" \
    --mode "$mode" \
    --repeat-block-id "$repeat_id" \
    --matrix-manifest-input "$manifest" \
    --matrix-id "$cell_matrix_id" \
    --arm-position "$arm_position" \
    --order-id "$order_id" \
    --execute \
    2>&1 | tee "$runner_log"
  runner_status=${PIPESTATUS[0]}
  set -e

  stop_gpu_sampler
  stop_server
  if [[ $runner_status -ne 0 ]]; then
    echo "cell_failed repeat=$repeat_id position=$arm_position mode=$mode" >&2
    exit "$runner_status"
  fi

  gpu_clear=0
  for _ in $(seq 1 60); do
    used_mib=$(nvidia-smi --id="$gpu_id" \
      --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [[ "$used_mib" =~ ^[0-9]+$ ]] && ((used_mib <= gpu_clear_limit_mib)); then
      gpu_clear=1
      break
    fi
    sleep 1
  done
  if [[ $gpu_clear -ne 1 ]]; then
    echo "GPU did not return to fresh-server baseline after $cell_key" >&2
    exit 1
  fi
  echo "cell_complete repeat=$repeat_id position=$arm_position mode=$mode"
done

if [[ $start_cell -eq 1 && $end_cell -eq 4 ]]; then
  /usr/bin/env \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH="$runner_pythonpath" \
    "$odr_python" -m ml_ttl.deepresearchbench_odr_dependency_lifecycle_summary \
    --results-root "$output_root" \
    --matrix-manifest "$manifest" \
    --output "$summary_output"
  echo "matrix_complete matrix_id=$matrix_id"
else
  echo "matrix_segment_complete start_cell=$start_cell end_cell=$end_cell"
fi
