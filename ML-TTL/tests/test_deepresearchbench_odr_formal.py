from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ml_ttl import deepresearchbench_odr_formal as formal
from ml_ttl import p4z_odr_topk_online_value as p4z


def test_formal_arrival_trace_contains_three_frozen_eight_task_waves() -> None:
    payload = formal.arrival_trace_payload()

    assert payload["trace_id"] == formal.TRACE_ID
    assert payload["dispatch_mode"] == "open_loop"
    assert len(payload["arrivals"]) == 24
    assert payload["wave_contract"] == {
        "wave_count": 3,
        "workflows_per_wave": 8,
        "wave_start_offsets_ms": [0.0, 240_000.0, 480_000.0],
        "intra_wave_offsets_ms": list(formal.INTRA_WAVE_OFFSETS_MS),
    }
    assert [payload["arrivals"][index]["offset_ms"] for index in (0, 8, 16)] == [
        0.0,
        240_000.0,
        480_000.0,
    ]
    assert [row["wave_index"] for row in payload["arrivals"]] == [
        *(0 for _ in range(8)),
        *(1 for _ in range(8)),
        *(2 for _ in range(8)),
    ]
    assert [row["task_id"] for row in payload["arrivals"]] == [
        spec["task_id"] for spec in formal.task_specs()
    ]


def test_formal_manifest_has_only_the_four_mainline_arms(monkeypatch) -> None:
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
    for name in mutated_names:
        monkeypatch.setattr(p4z, name, getattr(p4z, name))
    original_modes = dict(p4z.EXPERIMENT_MODES)

    try:
        manifest = formal.matrix_manifest()

        assert manifest["matrix_id"] == formal.MATRIX_ID
        assert manifest["workload_profile"] == formal.PROFILE_ID
        assert manifest["study_role"] == "prospective_formal_external_validity"
        assert manifest["powered_comparison"] is False
        assert manifest["planned_repeat_count"] == 1
        assert manifest["arm_roles"] == formal.ARM_ROLES
        assert manifest["arm_role_order"] == list(formal.ARM_ROLE_ORDER)
        assert manifest["candidate_arm_key"] == formal.ARM_ROLES["aware"]
        assert manifest["baseline_arm_keys"] == [
            formal.ARM_ROLES["capacity_matched_blind"],
            formal.ARM_ROLES["fixed_retention"],
            formal.ARM_ROLES["adaptive_continuum"],
        ]
        assert [cell["mode"] for cell in manifest["cells"]] == list(
            formal.ARM_SEQUENCE
        )
        assert len(manifest["cells"]) == 4
        assert {cell["repeat_block_id"] for cell in manifest["cells"]} == {"H1"}
        assert manifest["public_workload"]["selection_split"] == "formal"
        assert manifest["public_workload"]["task_count"] == 24
        assert manifest["public_workload"]["source_path"] == (
            "ML-TTL/data/e1u/deepresearchbench_query_469cce54.jsonl"
        )
        assert manifest["public_workload"]["evidence_origin"] == (
            "authored_local_systems_fixture_v1"
        )
        assert manifest["public_workload"]["content_quality_evaluation"] is False
        assert manifest["public_workload"]["race_or_fact_claim"] is False
        assert manifest["server_num_gpu_blocks_override"] == 512
        assert manifest["brief_max_tokens"] == 1_024
        assert manifest["brief_prompt_max_words"] == 400
        assert p4z.BRIEF_PROMPT_SUFFIX == formal.DRB_BRIEF_PROMPT_SUFFIX
        fake_dr = SimpleNamespace(
            transform_messages_into_research_topic_prompt="base prompt"
        )
        restore_prompt = p4z._install_brief_prompt_suffix(fake_dr)
        assert fake_dr.transform_messages_into_research_topic_prompt.endswith(
            formal.DRB_BRIEF_PROMPT_SUFFIX
        )
        restore_prompt()
        assert fake_dr.transform_messages_into_research_topic_prompt == "base prompt"
        assert manifest["supervisor_max_tokens"] == 768
        assert manifest["final_report_max_tokens"] == 1280
        assert manifest["computed_token_success_direction"] is None
        assert manifest["selector_score_frozen"] is True
        assert manifest["protocol_repairs"]["selector_or_controller_changed"] is False
        assert manifest["continuum_baseline_provenance"]["implementation"] == (
            "paper-derived adaptive-TTL scheduling/retention reproduction"
        )

    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_frozen_formal_manifest_passes_all_matrix_identity_checks(
    monkeypatch, tmp_path: Path
) -> None:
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
    for name in mutated_names:
        monkeypatch.setattr(p4z, name, getattr(p4z, name))
    original_modes = dict(p4z.EXPERIMENT_MODES)

    try:
        manifest = formal.matrix_manifest()
        manifest_path = tmp_path / "formal-manifest.json"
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
