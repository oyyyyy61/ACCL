from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ml_ttl import deepresearchbench_odr_dependency_lifecycle_m1 as m1
from ml_ttl import deepresearchbench_odr_formal as h1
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


def test_m1_reuses_h1_workload_and_builds_abba_cells(monkeypatch) -> None:
    original_modes = _isolate_p4z(monkeypatch)

    try:
        manifest = m1.matrix_manifest()
        current = p4z.EXPERIMENT_MODES[m1.CURRENT_MODE]
        lifecycle = p4z.EXPERIMENT_MODES[m1.LIFECYCLE_MODE]

        assert m1.ARRIVAL_TRACE_PATH == h1.ARRIVAL_TRACE_PATH
        assert m1.task_specs() == h1.task_specs()
        assert len(m1.task_specs()) == 24
        assert m1.CAPACITY_BLOCKS == h1.CAPACITY_BLOCKS == 512
        assert manifest["planned_repeat_count"] == 2
        assert manifest["formal_block_ids"] == ["M1A", "M1B"]
        assert [cell["mode"] for cell in manifest["cells"]] == [
            m1.CURRENT_MODE,
            m1.LIFECYCLE_MODE,
            m1.LIFECYCLE_MODE,
            m1.CURRENT_MODE,
        ]
        assert manifest["dependency_lifecycle_contract"]["enabled_by_arm"] == {
            current.arm_key: False,
            lifecycle.arm_key: True,
        }
        assert (
            replace(
                lifecycle,
                name=current.name,
                run_id=current.run_id,
                phase=current.phase,
                dependency_lifecycle_enabled=False,
            )
            == current
        )
        contract = manifest["dependency_lifecycle_contract"]
        assert contract["ranking_changed"] is False
        assert contract["release_budget_changed"] is False
        assert contract["ttl_changed"] is False
        assert contract["age_threshold_used"] is False
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_m1_cells_pass_matrix_identity_checks(monkeypatch, tmp_path: Path) -> None:
    original_modes = _isolate_p4z(monkeypatch)

    try:
        manifest = m1.matrix_manifest()
        manifest_path = tmp_path / "m1-dependency-lifecycle-manifest.json"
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


def test_m1_launcher_has_independent_four_cell_paths() -> None:
    launcher = (
        m1.PROJECT_ROOT
        / "tools/deepresearchbench_run_dependency_lifecycle_m1_20260811.sh"
    ).read_text(encoding="utf-8")

    assert f"runner_module={m1.__name__}" in launcher
    assert f"profile_id={m1.PROFILE_ID}" in launcher
    assert f"matrix_id={m1.MATRIX_ID}" in launcher
    assert "end_cell=${2:-4}" in launcher
    assert "length == 4" in launcher
    assert '"M1A", "M1A", "M1B", "M1B"' in launcher
    assert "guarded_headroom" not in launcher
