#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/.." && pwd)
python=${ACCL_ODR_PYTHON:-"$repo_root/.venv/bin/python"}

cd "$repo_root/ML-TTL"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src:$repo_root" \
  "$python" -m pytest -q -p no:cacheprovider \
  tests/test_p4aa_prospective_enriched_summary.py \
  tests/test_p4aa_prospective_exposure.py \
  tests/test_p4aa_prospective_workload.py \
  tests/test_p4ab_branching_pressure_summary.py \
  tests/test_p4ab_branching_pressure_workload.py \
  tests/test_p4ab_continuum_calibration.py \
  tests/test_p4ae_five_arm_summary.py \
  tests/test_p4ae_five_arm_workload.py \
  tests/test_deepresearchbench_odr_workload.py \
  tests/test_deepresearchbench_odr_snapshot.py \
  tests/test_deepresearchbench_odr_canary.py \
  tests/test_deepresearchbench_odr_controller_development.py \
  tests/test_deepresearchbench_odr_mainline_validation.py \
  tests/test_deepresearchbench_odr_formal_snapshot.py \
  tests/test_deepresearchbench_odr_formal.py \
  tests/test_deepresearchbench_odr_formal_h2_reverse.py \
  tests/test_deepresearchbench_odr_guarded_headroom_l1.py \
  tests/test_deepresearchbench_odr_dependency_lifecycle_m1.py \
  tests/test_deepresearchbench_odr_dependency_lifecycle_summary.py \
  tests/test_p4ac_capacity_matched_summary.py \
  tests/test_p4ad_branching_exposure_workload.py \
  tests/test_p4ad_capacity_matched_summary.py \
  tests/test_p4z_adaptive_headroom_development_summary.py \
  tests/test_p4z_baseline_matrix_summary.py \
  tests/test_p4z_odr_topk_online_value.py \
  tests/test_p4z_offline_selection_oracle.py \
  tests/test_p4z_ttft_development_summary.py \
  tests/test_p4z_workflow_metrics.py

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src:$repo_root" \
  "$python" tools/deepresearchbench_build_formal_evidence.py --check
