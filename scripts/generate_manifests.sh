#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/.." && pwd)
project_root="$repo_root/ML-TTL"
python=${ACCL_ODR_PYTHON:-"$repo_root/.venv/bin/python"}
runner="$project_root/src/ml_ttl/p4z_odr_topk_online_value.py"
output_dir=${ACCL_MANIFEST_OUTPUT_DIR:-"$project_root/configs/runtime"}
pythonpath="$project_root/src:$repo_root:$repo_root/third_party/vllm"

if [[ ! -x $python ]]; then
  echo "missing ACCL environment: $python; run scripts/setup.sh first" >&2
  exit 1
fi

mkdir -p "$output_dir"

generate_matrix() {
  local profile=$1
  local output=$2
  local temporary="${output}.tmp"
  rm -f "$temporary"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$pythonpath" \
    "$python" "$runner" --workload-profile "$profile" \
    --matrix-manifest-output "$temporary" >/dev/null
  mv "$temporary" "$output"
}

generate_development() {
  local profile=$1
  local matrix_id=$2
  local output=$3
  local temporary="${output}.tmp"
  rm -f "$temporary"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$pythonpath" \
    "$python" "$runner" --workload-profile "$profile" \
    --development-matrix-id "$matrix_id" \
    --development-manifest-output "$temporary" >/dev/null
  mv "$temporary" "$output"
}

generate_module_matrix() {
  local module=$1
  local output=$2
  local temporary="${output}.tmp"
  rm -f "$temporary"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$pythonpath" \
    "$python" -m "$module" \
    --matrix-manifest-output "$temporary" >/dev/null
  mv "$temporary" "$output"
}

generate_matrix p4aa-three-workflow-prospective-v1 \
  "$output_dir/p4aa_prospective_matrix.json"
generate_matrix p4ab-heldout-branching-pressure-v1-c512 \
  "$output_dir/p4ab_branching_pressure_established_matrix.json"
generate_matrix p4ab-heldout-branching-pressure-v1-c480 \
  "$output_dir/p4ab_branching_pressure_tight_matrix.json"
generate_matrix p4ae-heldout-six-workflow-five-arm-v1-c512 \
  "$output_dir/p4ae_five_arm_matrix.json"

generate_development p4z-two-workflow-v4 \
  p4z_accl_continuum_c512_dev_d1_v1 \
  "$output_dir/p4z_ttft_development_d1.json"
generate_development p4z-two-workflow-v4 \
  p4z_accl_adaptive_headroom_c512_dev_d2_v3 \
  "$output_dir/p4z_adaptive_headroom_development_d2.json"
generate_development p4ab-heldout-branching-pressure-v1-c512 \
  p4ab_accl_capacity_matched_c512_dev_c2_v1 \
  "$output_dir/p4ac_capacity_matched_c512_c2.json"
generate_development p4ad-heldout-four-way-branching-exposure-v1-c512 \
  p4ad_accl_capacity_matched_c512_dev_e1_v1 \
  "$output_dir/p4ad_capacity_matched_c512_e1.json"
generate_development p4ad-heldout-four-way-branching-exposure-v1-c512 \
  p4ad_accl_capacity_matched_c512_dev_e2_v1 \
  "$output_dir/p4ad_capacity_matched_c512_e2.json"
generate_development p4ad-heldout-four-way-branching-exposure-v1-c480 \
  p4ad_accl_capacity_matched_c480_dev_e3_v1 \
  "$output_dir/p4ad_capacity_matched_c480_e3.json"
generate_development p4ad-heldout-four-way-branching-exposure-v1-c512 \
  p4ad_accl_capacity_matched_c512_dev_e4_v1 \
  "$output_dir/p4ad_capacity_matched_c512_e4.json"

generate_module_matrix ml_ttl.deepresearchbench_odr_canary \
  "$output_dir/deepresearchbench_odr_canary_c512_d1.json"
generate_module_matrix ml_ttl.deepresearchbench_odr_controller_development \
  "$output_dir/deepresearchbench_odr_controller_c512_f1.json"
generate_module_matrix ml_ttl.deepresearchbench_odr_mainline_validation \
  "$output_dir/deepresearchbench_odr_mainline_validation_c512_d2.json"
generate_module_matrix ml_ttl.deepresearchbench_odr_formal \
  "$output_dir/deepresearchbench_odr_formal_c512_h1_v2.json"
generate_module_matrix ml_ttl.deepresearchbench_odr_formal_h2_reverse \
  "$output_dir/deepresearchbench_odr_formal_reverse_ab_c512_h2_v1.json"
generate_module_matrix ml_ttl.deepresearchbench_odr_guarded_headroom_l1 \
  "$output_dir/deepresearchbench_odr_guarded_headroom_c512_l1_v1.json"
generate_module_matrix ml_ttl.deepresearchbench_odr_dependency_lifecycle_m1 \
  "$output_dir/deepresearchbench_odr_dependency_lifecycle_c512_m1_v1.json"

echo "portable manifests written to $output_dir"
