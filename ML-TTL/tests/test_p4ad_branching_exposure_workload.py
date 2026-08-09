from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from ml_ttl import p4ad_branching_exposure_workload as p4ad
from ml_ttl import p4z_odr_topk_online_value as p4z


def _load_frozen_mcp():
    spec = importlib.util.spec_from_file_location(
        "p4ad_frozen_mcp_test",
        Path(p4ad.FROZEN_MCP_SCRIPT_PATH),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_p4ad_exports_four_way_workload_and_four_arm_matrix_contract():
    assert p4ad.PROFILE_ID == p4ad.PROFILE_IDS["established"]
    assert p4ad.MATRIX_ID == p4ad.MATRIX_IDS["established"]
    assert p4ad.CAPACITY_BLOCKS == {"established": 512, "tight": 480}
    assert p4ad.USABLE_BLOCKS == {"established": 511, "tight": 479}
    assert p4ad.BRANCHES_PER_WORKFLOW == 4
    assert p4ad.TOP_K == 1
    assert len(p4ad.TASK_SPECS) == 3
    assert all(len(task["candidate_phrases"]) == 4 for task in p4ad.TASK_SPECS)
    assert all(len(task["candidate_doc_ids"]) == 4 for task in p4ad.TASK_SPECS)
    assert all(
        len(set(task["candidate_phrases"])) == 4 for task in p4ad.TASK_SPECS
    )
    assert all(len(set(task["candidate_doc_ids"])) == 4 for task in p4ad.TASK_SPECS)

    expected_modes = {p4ad.AWARE_MODE, *p4ad.BASELINE_MODES}
    assert set(p4ad.ORDERS) == {"Q1", "Q2", "Q3", "Q4"}
    assert all(set(order) == expected_modes for order in p4ad.ORDERS.values())
    assert all(len(order) == 4 for order in p4ad.ORDERS.values())
    assert p4ad.SUPERVISOR_ORCHESTRATION_CONTRACT["fanout_turn"] == (
        "ConductResearch",
    ) * 4


def test_p4ad_arrival_trace_freezes_staggering_task_order_and_source_hashes():
    trace_bytes = p4ad.ARRIVAL_TRACE_PATH.read_bytes()
    trace = json.loads(trace_bytes)
    expected_task_hash = hashlib.sha256(
        json.dumps(
            list(p4ad.TASK_SPECS),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    expected_mcp_hash = hashlib.sha256(
        p4ad.FROZEN_MCP_SCRIPT_PATH.read_bytes()
    ).hexdigest()

    assert trace["dispatch_mode"] == "open_loop"
    assert [row["arrival_index"] for row in trace["arrivals"]] == [0, 1, 2]
    assert [row["offset_ms"] for row in trace["arrivals"]] == [
        0.0,
        25_000.0,
        29_000.0,
    ]
    assert [row["task_id"] for row in trace["arrivals"]] == [
        task["task_id"] for task in p4ad.TASK_SPECS
    ]
    assert trace["frozen_mcp_snapshot_id"] == p4ad.FROZEN_MCP_SNAPSHOT_ID
    assert trace["task_specs_sha256"] == expected_task_hash
    assert trace["frozen_mcp_script_sha256"] == expected_mcp_hash


def test_p4ad_frozen_corpus_identifies_all_twelve_candidate_documents():
    frozen_mcp = _load_frozen_mcp()
    expected_doc_ids = {
        doc_id for task in p4ad.TASK_SPECS for doc_id in task["candidate_doc_ids"]
    }

    assert set(frozen_mcp.DOCS) == expected_doc_ids
    assert len(frozen_mcp.DOCS) == 12
    assert frozen_mcp.CORPUS_SNAPSHOT_ID == p4ad.FROZEN_MCP_SNAPSHOT_ID
    assert frozen_mcp.SEARCH_SCORER_VERSION == p4ad.FROZEN_MCP_SEARCH_SCORER_VERSION
    for task in p4ad.TASK_SPECS:
        for phrase, doc_id in zip(
            task["candidate_phrases"], task["candidate_doc_ids"], strict=True
        ):
            ranked = frozen_mcp._rank_documents(phrase, 3)
            assert ranked[0]["doc_id"] == doc_id
            assert float(ranked[0]["score"]) - float(ranked[1]["score"]) >= 0.05
            assert all(
                row["snapshot_id"] == p4ad.FROZEN_MCP_SNAPSHOT_ID for row in ranked
            )


def test_p4ad_exposure_contract_targets_lifecycle_contrast_without_endpoint_gate():
    requirements = " ".join(p4ad.EXPOSURE_REQUIREMENTS).lower()
    boundary = p4ad.CLAIM_BOUNDARY.lower()

    assert "hindsight-dead" in requirements
    assert "lower-value live lease" in requirements
    assert "confirmed winner or fan-in" in requirements
    assert "victim identity" in requirements
    assert "two reclaimed kv blocks" in requirements
    assert "exposure qualification is diagnostic" in boundary
    assert "without serving as an asset-validation gate" in boundary


@pytest.mark.parametrize("level", ("established", "tight"))
def test_p4ad_pressure_level_round_trips(level):
    assert p4ad.pressure_level(p4ad.PROFILE_IDS[level]) == level


def test_p4ad_pressure_level_rejects_unknown_profile():
    with pytest.raises(ValueError, match="unsupported P4ad profile"):
        p4ad.pressure_level("unknown-profile")


def test_p4ad_runner_profile_installs_four_way_development_contract(
    monkeypatch,
    tmp_path,
):
    mutated_names = (
        "ARRIVAL_TRACE_PATH",
        "BASELINE_ARRIVAL_TRACE_SHA256",
        "BASELINE_BASELINE_ARM_KEYS",
        "BASELINE_BOOTSTRAP_SEED",
        "BASELINE_CANDIDATE_ARM_KEY",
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
        "BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH",
        "BRANCHES_PER_WORKFLOW",
        "CONTINUUM_ADAPTIVE_CALIBRATION_PATH",
        "DEVELOPMENT_ONLY_MODE_NAMES",
        "FROZEN_MCP_SCRIPT_PATH",
        "FROZEN_MCP_SEARCH_SCORER_VERSION",
        "FROZEN_MCP_SNAPSHOT_ID",
        "PRESSURE_TIMEOUT_S",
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
        p4z.configure_workload_profile(p4ad.PROFILE_ID)
        trace = p4z.load_arrival_trace()
        manifest = p4z.development_block_manifest(
            p4z.DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID
        )

        assert p4z.BRANCHES_PER_WORKFLOW == 4
        assert "exactly 4 independent" in p4z.TOPK_SUPERVISOR_SUFFIX
        assert p4z.TASK_SPECS == p4ad.TASK_SPECS
        assert [row["offset_ms"] for row in trace["arrivals"]] == [
            0.0,
            25_000.0,
            29_000.0,
        ]
        assert manifest["matrix_id"] == (
            p4z.DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID
        )
        assert manifest["repeat_block_id"] == "E1"
        assert manifest["workflow_count_per_cell"] == 3
        assert manifest["capacity_matching_contract"][
            "max_absolute_reclaimed_block_delta"
        ] == 2
        assert [cell["mode"] for cell in manifest["cells"]] == [
            p4ad.AWARE_MODE,
            p4z.CAPACITY_MATCHED_MODE,
        ]

        reverse_manifest = p4z.development_block_manifest(
            p4z.DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID
        )
        assert reverse_manifest["repeat_block_id"] == "E4"
        assert reverse_manifest["order_id"] == ">".join(
            (p4z.CAPACITY_MATCHED_MODE, p4ad.AWARE_MODE)
        )
        assert [cell["mode"] for cell in reverse_manifest["cells"]] == [
            p4z.CAPACITY_MATCHED_MODE,
            p4ad.AWARE_MODE,
        ]
        reverse_manifest_path = tmp_path / "p4ad-e4-manifest.json"
        reverse_manifest_path.write_text(
            json.dumps(reverse_manifest), encoding="utf-8"
        )
        for position, mode_name in enumerate(
            (p4z.CAPACITY_MATCHED_MODE, p4ad.AWARE_MODE),
            start=1,
        ):
            checks = p4z._development_block_checks(
                reverse_manifest_path,
                p4z.EXPERIMENT_MODES[mode_name],
                matrix_id=(
                    p4z.DEVELOPMENT_P4AD_CAPACITY_MATCHED_C512_E4_MATRIX_ID
                ),
                repeat_block_id="E4",
                arm_position=position,
                order_id=reverse_manifest["order_id"],
            )
            assert all(checks.values()), checks

        manifest_path = tmp_path / "p4ad-e1-manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        for position, mode_name in enumerate(
            (p4ad.AWARE_MODE, p4z.CAPACITY_MATCHED_MODE),
            start=1,
        ):
            checks = p4z._development_block_checks(
                manifest_path,
                p4z.EXPERIMENT_MODES[mode_name],
                matrix_id=p4z.DEVELOPMENT_P4AD_CAPACITY_MATCHED_MATRIX_ID,
                repeat_block_id="E1",
                arm_position=position,
                order_id=manifest["order_id"],
            )
            assert all(checks.values()), checks
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_p4ad_c480_capacity_matched_development_contract(monkeypatch, tmp_path):
    mutated_names = (
        "ARRIVAL_TRACE_PATH",
        "BASELINE_ARRIVAL_TRACE_SHA256",
        "BASELINE_BASELINE_ARM_KEYS",
        "BASELINE_BOOTSTRAP_SEED",
        "BASELINE_CANDIDATE_ARM_KEY",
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
        "BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH",
        "BRANCHES_PER_WORKFLOW",
        "CONTINUUM_ADAPTIVE_CALIBRATION_PATH",
        "DEVELOPMENT_ONLY_MODE_NAMES",
        "FROZEN_MCP_SCRIPT_PATH",
        "FROZEN_MCP_SEARCH_SCORER_VERSION",
        "FROZEN_MCP_SNAPSHOT_ID",
        "PRESSURE_TIMEOUT_S",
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
        p4z.configure_workload_profile(p4ad.PROFILE_IDS["tight"])
        manifest = p4z.development_block_manifest(
            p4z.DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID
        )

        assert manifest["workload_profile"] == p4ad.PROFILE_IDS["tight"]
        assert manifest["server_num_gpu_blocks_override"] == 480
        assert manifest["runtime_usable_blocks"] == 479
        assert manifest["server_launch_contract"]["num_gpu_blocks_override"] == 480
        assert manifest["repeat_block_id"] == "E3"
        assert [cell["mode"] for cell in manifest["cells"]] == [
            p4ad.AWARE_MODE,
            p4z.CAPACITY_MATCHED_MODE,
        ]

        manifest_path = tmp_path / "p4ad-c480-e3-manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        for position, mode_name in enumerate(
            (p4ad.AWARE_MODE, p4z.CAPACITY_MATCHED_MODE),
            start=1,
        ):
            checks = p4z._development_block_checks(
                manifest_path,
                p4z.EXPERIMENT_MODES[mode_name],
                matrix_id=(
                    p4z.DEVELOPMENT_P4AD_CAPACITY_MATCHED_C480_E3_MATRIX_ID
                ),
                repeat_block_id="E3",
                arm_position=position,
                order_id=manifest["order_id"],
            )
            assert all(checks.values()), checks
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_p4ad_supervisor_normalizer_emits_four_calls_and_profile_schema(monkeypatch):
    monkeypatch.setattr(
        p4z,
        "SUPERVISOR_ORCHESTRATION_CONTRACT",
        dict(p4ad.SUPERVISOR_ORCHESTRATION_CONTRACT),
    )
    calls, audit = p4z.normalize_p4ab_supervisor_tool_calls(
        workflow_id="workflow",
        task_spec=dict(p4ad.TASK_SPECS[0]),
        turn_index=1,
        raw_tool_calls=[],
    )

    assert [call["name"] for call in calls] == ["ConductResearch"] * 4
    assert audit is not None
    assert audit["schema_version"] == (
        p4ad.SUPERVISOR_ORCHESTRATION_CONTRACT["schema_version"]
    )
    assert audit["effective_tool_call_count"] == 4


def test_workflow_config_matches_profile_branch_concurrency(monkeypatch):
    monkeypatch.setattr(p4z, "BRANCHES_PER_WORKFLOW", 4)
    monkeypatch.setattr(
        p4z.p4w,
        "_workflow_config",
        lambda _workflow_id, _callback: {"configurable": {}},
    )

    config = p4z._workflow_config("workflow", object())

    assert config["configurable"]["max_concurrent_research_units"] == 4
