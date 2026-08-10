from __future__ import annotations

from ml_ttl import deepresearchbench_odr_mainline_validation as mainline
from ml_ttl import p4z_odr_topk_online_value as p4z


def test_mainline_manifest_restores_three_paper_arms(monkeypatch) -> None:
    mutated_names = (
        "ARRIVAL_TRACE_PATH",
        "BASELINE_ARRIVAL_TRACE_SHA256",
        "BASELINE_ARM_ROLES",
        "BASELINE_BASELINE_ARM_KEYS",
        "BASELINE_BOOTSTRAP_SEED",
        "BASELINE_CANDIDATE_ARM_KEY",
        "BASELINE_CRITICALITY_TREATMENT_ROLE",
        "BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION",
        "BASELINE_EXPOSURE_REQUIREMENTS",
        "BASELINE_MATRIX_CLAIM_BOUNDARY",
        "BASELINE_MATRIX_ID",
        "BASELINE_MATRIX_MODE_NAMES",
        "BASELINE_MATRIX_ORDERS",
        "BASELINE_MATRIX_SCHEMA",
        "BASELINE_PLANNED_REPEAT_COUNT",
        "BASELINE_RUNTIME_USABLE_BLOCKS",
        "BASELINE_SERVER_LAUNCH_CONTRACT",
        "BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE",
        "BASELINE_SLO_JCT_MS",
        "BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH",
        "BASELINE_SUMMARY_SCHEMA_VERSION",
        "BARRIER_TIMEOUT_S",
        "BRIEF_MAX_TOKENS",
        "BRANCHES_PER_WORKFLOW",
        "CONTINUUM_ADAPTIVE_CALIBRATION_PATH",
        "DEVELOPMENT_ONLY_MODE_NAMES",
        "FROZEN_MCP_SCRIPT_PATH",
        "FROZEN_MCP_SEARCH_SCORER_VERSION",
        "FROZEN_MCP_SNAPSHOT_ID",
        "NODE_REQUEST_OVERRIDES",
        "PRESSURE_TIMEOUT_S",
        "SUPERVISOR_MAX_TOKENS",
        "SUPERVISOR_ORCHESTRATION_CONTRACT",
        "TASK_SPECS",
        "TOPK_SUPERVISOR_SUFFIX",
        "WORKLOAD_CONFIG_SOURCE_PATH",
        "WORKLOAD_PROFILE",
    )
    for name in mutated_names:
        monkeypatch.setattr(p4z, name, getattr(p4z, name))
    original_modes = dict(p4z.EXPERIMENT_MODES)

    try:
        manifest = mainline.matrix_manifest()

        assert manifest["matrix_id"] == mainline.MATRIX_ID
        assert manifest["study_role"] == "mainline_integration_validation"
        assert manifest["powered_comparison"] is False
        assert manifest["final_report_max_tokens"] == 1280
        assert [cell["mode"] for cell in manifest["cells"]] == list(
            mainline.ARM_SEQUENCE
        )
        assert {cell["repeat_block_id"] for cell in manifest["cells"]} == {"D2"}
        assert manifest["arm_roles"] == mainline.arm_roles()
        assert manifest["candidate_arm_key"] == mainline.arm_roles()["aware"]
        assert manifest["baseline_arm_keys"] == [
            mainline.arm_roles()["capacity_matched_blind"],
            mainline.arm_roles()["adaptive_continuum"],
        ]
        assert manifest["public_workload"]["task_count"] == 8
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)
