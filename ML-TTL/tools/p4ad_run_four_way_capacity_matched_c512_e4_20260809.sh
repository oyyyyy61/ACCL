#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/accl_env.sh"

exec /usr/bin/env \
  P4AC_OUTPUT_ROOT="${P4AD_OUTPUT_ROOT:-$repo_root/runs/p4ad_capacity_matched_c512_e4}" \
  P4AC_MANIFEST="${P4AD_MANIFEST:-$project_root/configs/runtime/p4ad_capacity_matched_c512_e4.json}" \
  P4AC_MCP_SCRIPT="$project_root/tools/p4ad_frozen_mcp.py" \
  P4AC_EXTERNAL_MCP="${P4AD_EXTERNAL_MCP:-0}" \
  P4AC_WORKLOAD_PROFILE=p4ad-heldout-four-way-branching-exposure-v1-c512 \
  P4AC_MATRIX_ID=p4ad_accl_capacity_matched_c512_dev_e4_v1 \
  P4AC_REPEAT_ID=E4 \
  P4AC_CAPACITY=512 \
  P4AC_REVERSE_ORDER=1 \
  "$project_root/tools/p4ac_run_capacity_matched_canary_20260809.sh" "$@"
