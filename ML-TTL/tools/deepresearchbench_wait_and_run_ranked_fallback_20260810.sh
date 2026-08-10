#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/accl_env.sh"
gpu_idle_memory_limit_mib=${DRB_GPU_IDLE_MEMORY_LIMIT_MIB:-1024}
gpu_wait_poll_s=${DRB_GPU_WAIT_POLL_S:-10}
stable_checks=0
poll_count=0

while ((stable_checks < 3)); do
  used_mib=$(nvidia-smi \
    --id="$gpu_id" \
    --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  utilization=$(nvidia-smi \
    --id="$gpu_id" \
    --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  if [[ "$used_mib" =~ ^[0-9]+$ ]] \
    && ((used_mib <= gpu_idle_memory_limit_mib)); then
    stable_checks=$((stable_checks + 1))
  else
    stable_checks=0
  fi
  if ((poll_count % 6 == 0)); then
    echo "gpu_wait memory_mib=$used_mib utilization_percent=$utilization stable=$stable_checks/3"
  fi
  poll_count=$((poll_count + 1))
  if ((stable_checks < 3)); then
    sleep "$gpu_wait_poll_s"
  fi
done

echo "gpu_ready launching=deepresearchbench_odr_controller_c512_f1_v1"
exec "$project_root/tools/deepresearchbench_run_ranked_fallback_development_20260810.sh" "$@"
