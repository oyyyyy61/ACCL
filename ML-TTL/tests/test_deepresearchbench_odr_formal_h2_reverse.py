from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ml_ttl import deepresearchbench_odr_formal as h1
from ml_ttl import deepresearchbench_odr_formal_h2_reverse as h2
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


def test_h2_reuses_the_exact_h1_v2_frozen_workload_contract() -> None:
    assert h2.ARRIVAL_TRACE_PATH == h1.ARRIVAL_TRACE_PATH
    assert h2.TRACE_ID == h1.TRACE_ID
    assert h2.task_specs() == h1.task_specs()
    assert h2.ARRIVAL_OFFSETS_MS == h1.ARRIVAL_OFFSETS_MS
    assert h2.CAPACITY_BLOCKS == h1.CAPACITY_BLOCKS == 512
    assert h2.USABLE_BLOCKS == h1.USABLE_BLOCKS == 511
    assert h2.WORKFLOW_ADMINISTRATIVE_DEADLINE_S == (
        h1.WORKFLOW_ADMINISTRATIVE_DEADLINE_S
    )
    assert h2.SLO_JCT_MS == h1.SLO_JCT_MS == 75_000
    assert h2.DRB_BRIEF_MAX_TOKENS == h1.DRB_BRIEF_MAX_TOKENS == 1_024
    assert h2.DRB_SUPERVISOR_MAX_TOKENS == h1.DRB_SUPERVISOR_MAX_TOKENS
    assert h2.DRB_FINAL_REPORT_MAX_TOKENS == h1.DRB_FINAL_REPORT_MAX_TOKENS
    assert h2.DRB_BRIEF_PROMPT_SUFFIX == h1.DRB_BRIEF_PROMPT_SUFFIX


def test_h2_manifest_contains_only_blind_then_aware(monkeypatch) -> None:
    original_modes = _isolate_p4z(monkeypatch)

    try:
        h1.configure_runner()
        h1_modes = {
            mode_name: p4z.EXPERIMENT_MODES[mode_name]
            for mode_name in (h2.BLIND_MODE, h2.AWARE_MODE)
        }

        manifest = h2.matrix_manifest()

        assert manifest["matrix_id"] == h2.MATRIX_ID
        assert manifest["workload_profile"] == h2.PROFILE_ID
        assert manifest["study_role"] == "prospective_order_reversal_validation"
        assert manifest["powered_comparison"] is False
        assert manifest["planned_repeat_count"] == 1
        assert manifest["formal_block_id"] == "H2"
        assert manifest["arm_roles"] == h2.ARM_ROLES
        assert manifest["arm_role_order"] == list(h2.ARM_ROLE_ORDER)
        assert manifest["execution_arm_order"] == [
            "capacity_matched_blind",
            "aware",
        ]
        assert manifest["candidate_arm_key"] == h2.ARM_ROLES["aware"]
        assert manifest["baseline_arm_keys"] == [h2.ARM_ROLES["capacity_matched_blind"]]
        assert [cell["mode"] for cell in manifest["cells"]] == [
            h2.BLIND_MODE,
            h2.AWARE_MODE,
        ]
        assert [cell["arm_position"] for cell in manifest["cells"]] == [1, 2]
        assert {cell["repeat_block_id"] for cell in manifest["cells"]} == {"H2"}
        assert len(manifest["cells"]) == 2
        assert manifest["protocol_parent"] == {
            "matrix_id": h1.MATRIX_ID,
            "profile_id": h1.PROFILE_ID,
            "repeat_block_id": h1.REPEAT_BLOCK_ID,
            "shared_trace_id": h1.TRACE_ID,
            "shared_arrival_trace_sha256": p4z.p4v._sha256(h1.ARRIVAL_TRACE_PATH),
        }
        reversal = manifest["order_reversal_contract"]
        assert reversal["source_leading_arm_order"] == [
            "aware",
            "capacity_matched_blind",
        ]
        assert reversal["h2_execution_arm_order"] == [
            "capacity_matched_blind",
            "aware",
        ]
        assert reversal["shared_arm_behavior_changed"] is False
        assert reversal["selector_or_controller_changed"] is False
        assert manifest["computed_token_success_direction"] is None
        assert "continuum_baseline_provenance" not in manifest
        assert "fixed_baseline_provenance" not in manifest
        assert manifest["public_workload"]["task_count"] == 24
        assert manifest["public_workload"]["selection_split"] == "formal"
        assert manifest["public_workload"]["evidence_snapshot_sha256"] == (
            h1.snapshot.EVIDENCE_SNAPSHOT_SHA256
        )

        matrix_id, block_ids, cells, roles = p4ab_summary._matrix_cells(manifest)
        assert matrix_id == h2.MATRIX_ID
        assert block_ids == ["H2"]
        assert len(cells) == 2
        assert roles == h2.ARM_ROLES

        for mode_name, h1_mode in h1_modes.items():
            h2_mode = p4z.EXPERIMENT_MODES[mode_name]
            assert (
                replace(h2_mode, run_id=h1_mode.run_id, phase=h1_mode.phase,) == h1_mode
            )
            assert (h2_mode.run_id, h2_mode.phase) == h2.RUN_IDENTITIES[mode_name]
            assert h2_mode.run_id != h1_mode.run_id
            assert h2_mode.phase != h1_mode.phase
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_h2_manifest_passes_each_baseline_matrix_identity_check(
    monkeypatch, tmp_path: Path
) -> None:
    original_modes = _isolate_p4z(monkeypatch)

    try:
        manifest = h2.matrix_manifest()
        manifest_path = tmp_path / "h2-reverse-manifest.json"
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


def test_h2_launcher_uses_only_independent_h2_paths_and_ids() -> None:
    launcher = (
        h2.PROJECT_ROOT / "tools/deepresearchbench_run_formal_h2_reverse_20260810.sh"
    ).read_text(encoding="utf-8")

    assert "runner_module=ml_ttl.deepresearchbench_odr_formal_h2_reverse" in launcher
    assert f"profile_id={h2.PROFILE_ID}" in launcher
    assert f"matrix_id={h2.MATRIX_ID}" in launcher
    assert "repeat_id=H2" in launcher
    assert "end_cell=${2:-2}" in launcher
    assert "length == 2" in launcher
    assert h1.MATRIX_ID not in launcher
    assert "e1u_deepresearchbench_odr_formal_c512_h1_v2_20260810" not in launcher
