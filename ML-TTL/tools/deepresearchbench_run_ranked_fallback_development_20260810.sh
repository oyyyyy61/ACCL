#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/accl_env.sh"
export DRB_CANARY_RUNNER_MODULE=ml_ttl.deepresearchbench_odr_controller_development
export DRB_CANARY_PROFILE_ID=deepresearchbench-odr-controller-dev-three-arm-v1-c512
export DRB_CANARY_MATRIX_ID=deepresearchbench_odr_controller_c512_f1_v1
export DRB_CANARY_STUDY_ROLE=bounded_controller_development
export DRB_CANARY_REPEAT_ID=F1
export DRB_CANARY_OUTPUT_ROOT=${DRB_CANARY_OUTPUT_ROOT:-"$repo_root/runs/deepresearchbench_odr_controller_c512_f1"}
export DRB_CANARY_MANIFEST=${DRB_CANARY_MANIFEST:-"$project_root/configs/runtime/deepresearchbench_odr_controller_c512_f1.json"}
export DRB_CANARY_SUMMARY_OUTPUT=${DRB_CANARY_SUMMARY_OUTPUT:-"$DRB_CANARY_OUTPUT_ROOT/summary.json"}

exec "$project_root/tools/deepresearchbench_run_three_arm_canary_20260810.sh" "$@"
