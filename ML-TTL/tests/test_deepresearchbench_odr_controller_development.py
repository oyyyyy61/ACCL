from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from ml_ttl import deepresearchbench_odr_controller_development as dev
from ml_ttl import p4ab_branching_pressure_summary as summary
from ml_ttl import p4z_odr_topk_online_value as p4z


def test_controller_development_changes_only_overlimit_control(
    monkeypatch, tmp_path: Path
):
    trace_path = tmp_path / "arrival.json"
    trace_path.write_text(
        json.dumps(dev.canary.arrival_trace_payload(), indent=2) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dev, "ARRIVAL_TRACE_PATH", trace_path)
    monkeypatch.setattr(
        dev.canary,
        "ARRIVAL_TRACE_PATH",
        dev.canary.ARRIVAL_TRACE_PATH,
    )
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
        manifest = dev.matrix_manifest()
        current = p4z.EXPERIMENT_MODES[dev.CURRENT_MODE]
        ranked = p4z.EXPERIMENT_MODES[dev.RANKED_FALLBACK_MODE]
        blind = p4z.EXPERIMENT_MODES[dev.BLIND_MODE]

        current_contract = asdict(current)
        ranked_contract = asdict(ranked)
        for key in ("name", "run_id", "phase", "hard_admission_overlimit_policy"):
            current_contract.pop(key)
            ranked_contract.pop(key)
        assert current_contract == ranked_contract
        assert current.hard_admission_overlimit_policy == "release_all"
        assert ranked.hard_admission_overlimit_policy == "v5_ranked_prefix"
        assert blind.hard_admission_overlimit_policy == "release_all"

        assert manifest["matrix_id"] == dev.MATRIX_ID
        assert manifest["study_role"] == "bounded_controller_development"
        assert manifest["powered_comparison"] is False
        assert [cell["mode"] for cell in manifest["cells"]] == list(
            dev.ARM_SEQUENCE
        )
        assert [cell["repeat_block_id"] for cell in manifest["cells"]] == [
            "F1",
            "F1",
            "F1",
        ]
        assert manifest["candidate_arm_key"] == ranked.arm_key
        assert manifest["baseline_arm_keys"] == [current.arm_key, blind.arm_key]
        assert manifest["brief_max_tokens"] == 768
        assert manifest["supervisor_max_tokens"] == 768
        assert manifest["final_report_max_tokens"] == 1280
        assert manifest["controller_treatment"]["selector_score_frozen"] is True
        assert summary._arm_role_contract(manifest) == dev.arm_roles()

        manifest_path = tmp_path / "matrix.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        for cell in manifest["cells"]:
            checks = p4z._baseline_matrix_checks(
                manifest_path,
                p4z.EXPERIMENT_MODES[cell["mode"]],
                matrix_id=cell["matrix_id"],
                repeat_block_id=cell["repeat_block_id"],
                arm_position=cell["arm_position"],
                order_id=cell["order_id"],
            )
            assert all(checks.values()), checks
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)
