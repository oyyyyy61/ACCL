from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ml_ttl import deepresearchbench_odr_formal as h1
from ml_ttl import deepresearchbench_odr_guarded_headroom_l1 as l1
from ml_ttl import p4ab_branching_pressure_summary as p4ab_summary
from ml_ttl import p4z_odr_topk_online_value as p4z


MUTATED_P4Z_NAMES = (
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
    "BRIEF_PROMPT_SUFFIX",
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


def _isolate_p4z(monkeypatch) -> dict[str, p4z.ExperimentMode]:
    for name in MUTATED_P4Z_NAMES:
        monkeypatch.setattr(p4z, name, getattr(p4z, name))
    return dict(p4z.EXPERIMENT_MODES)


def test_l1_reuses_the_exact_h1_v2_frozen_workload_contract() -> None:
    assert l1.ARRIVAL_TRACE_PATH == h1.ARRIVAL_TRACE_PATH
    assert l1.TRACE_ID == h1.TRACE_ID
    assert l1.task_specs() == h1.task_specs()
    assert len(l1.task_specs()) == 24
    assert l1.ARRIVAL_OFFSETS_MS == h1.ARRIVAL_OFFSETS_MS
    assert l1.CAPACITY_BLOCKS == h1.CAPACITY_BLOCKS == 512
    assert l1.USABLE_BLOCKS == h1.USABLE_BLOCKS == 511
    assert l1.WORKFLOW_ADMINISTRATIVE_DEADLINE_S == (
        h1.WORKFLOW_ADMINISTRATIVE_DEADLINE_S
    )
    assert l1.SLO_JCT_MS == h1.SLO_JCT_MS == 75_000
    assert l1.DRB_BRIEF_MAX_TOKENS == h1.DRB_BRIEF_MAX_TOKENS == 1_024
    assert l1.DRB_SUPERVISOR_MAX_TOKENS == h1.DRB_SUPERVISOR_MAX_TOKENS
    assert l1.DRB_FINAL_REPORT_MAX_TOKENS == h1.DRB_FINAL_REPORT_MAX_TOKENS


def test_l1_manifest_contains_only_guarded_then_current(monkeypatch) -> None:
    original_modes = _isolate_p4z(monkeypatch)

    try:
        manifest = l1.matrix_manifest()
        guarded = p4z.EXPERIMENT_MODES[l1.GUARDED_MODE]
        current = p4z.EXPERIMENT_MODES[l1.CURRENT_MODE]

        assert manifest["matrix_id"] == l1.MATRIX_ID
        assert manifest["workload_profile"] == l1.PROFILE_ID
        assert manifest["study_role"] == "bounded_guarded_headroom_development"
        assert manifest["powered_comparison"] is False
        assert manifest["planned_repeat_count"] == 1
        assert manifest["formal_block_id"] == "L1"
        assert manifest["arm_roles"] == l1.ARM_ROLES
        assert manifest["arm_role_order"] == list(l1.ARM_ROLE_ORDER)
        assert manifest["execution_arm_order"] == ["aware", "current_headroom"]
        assert manifest["candidate_arm_key"] == l1.ARM_ROLES["aware"]
        assert manifest["baseline_arm_keys"] == [l1.ARM_ROLES["current_headroom"]]
        assert [cell["mode"] for cell in manifest["cells"]] == [
            l1.GUARDED_MODE,
            l1.CURRENT_MODE,
        ]
        assert [cell["arm_position"] for cell in manifest["cells"]] == [1, 2]
        assert {cell["repeat_block_id"] for cell in manifest["cells"]} == {"L1"}

        contract = manifest["guarded_headroom_contract"]
        assert contract["base_subset_behavior_changed"] is False
        assert contract["selector_or_controller_changed"] is False
        budget = manifest["adaptive_headroom_budget"]
        assert budget["max_extra_leases_per_action"] == 1
        assert budget["max_extra_reclaimable_blocks_per_action"] == 128
        per_arm = budget["arm_specific_optional_extra_eligibility"]
        assert per_arm[guarded.arm_key]["guard_enabled"] is True
        assert per_arm[current.arm_key]["guard_enabled"] is False
        assert "confirmed_pending_extra_leases_allowed" not in budget
        assert not any(
            "rejection_reason" in item for item in manifest["required_telemetry"]
        )

        assert guarded.adaptive_headroom_off_critical_non_confirmed_only is True
        assert current.adaptive_headroom_off_critical_non_confirmed_only is False
        assert replace(
            guarded,
            name=current.name,
            run_id=current.run_id,
            phase=current.phase,
            adaptive_headroom_off_critical_non_confirmed_only=False,
        ) == current
        assert (guarded.run_id, guarded.phase) == l1.RUN_IDENTITIES[l1.GUARDED_MODE]
        assert (current.run_id, current.phase) == l1.RUN_IDENTITIES[l1.CURRENT_MODE]

        assert manifest["computed_token_success_direction"] is None
        assert "continuum_baseline_provenance" not in manifest
        assert "fixed_baseline_provenance" not in manifest
        assert manifest["public_workload"]["task_count"] == 24
        assert manifest["public_workload"]["selection_split"] == "formal"

        matrix_id, block_ids, cells, roles = p4ab_summary._matrix_cells(manifest)
        assert matrix_id == l1.MATRIX_ID
        assert block_ids == ["L1"]
        assert len(cells) == 2
        assert roles == l1.ARM_ROLES
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_l1_manifest_passes_each_matrix_identity_check(
    monkeypatch, tmp_path: Path
) -> None:
    original_modes = _isolate_p4z(monkeypatch)

    try:
        manifest = l1.matrix_manifest()
        manifest_path = tmp_path / "l1-guarded-headroom-manifest.json"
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


def test_l1_launcher_uses_only_independent_l1_paths_and_ids() -> None:
    launcher = (
        l1.PROJECT_ROOT / "tools/deepresearchbench_run_guarded_headroom_l1_20260810.sh"
    ).read_text(encoding="utf-8")

    assert "runner_module=ml_ttl.deepresearchbench_odr_guarded_headroom_l1" in launcher
    assert f"profile_id={l1.PROFILE_ID}" in launcher
    assert f"matrix_id={l1.MATRIX_ID}" in launcher
    assert "repeat_id=L1" in launcher
    assert "end_cell=${2:-2}" in launcher
    assert "length == 2" in launcher
    assert "formal_h2_reverse" not in launcher
    assert "reverse_ab_c512_h2" not in launcher
    assert "e1u_deepresearchbench_odr_formal_c512_h1_v2_20260810" not in launcher
