from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from ml_ttl import p4aa_prospective_workload as p4aa
from ml_ttl import p4ab_branching_pressure_workload as p4ab
from ml_ttl import p4ad_branching_exposure_workload as p4ad
from ml_ttl import p4ae_five_arm_workload as p4ae
from ml_ttl import p4z_odr_topk_online_value as p4z


class _FastMCPStub:
    def __init__(self, *_args, **_kwargs):
        pass

    def tool(self, **_kwargs):
        return lambda function: function

    def run(self, **_kwargs):
        raise AssertionError("the MCP server must not run in a unit test")


def _load_frozen_mcp():
    mcp_package = types.ModuleType("mcp")
    server_package = types.ModuleType("mcp.server")
    fastmcp_package = types.ModuleType("mcp.server.fastmcp")
    fastmcp_package.FastMCP = _FastMCPStub
    modules = {
        "mcp": mcp_package,
        "mcp.server": server_package,
        "mcp.server.fastmcp": fastmcp_package,
    }
    spec = importlib.util.spec_from_file_location(
        "p4ae_frozen_mcp_test",
        Path(p4ae.FROZEN_MCP_SCRIPT_PATH),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


def _task_hash() -> str:
    return hashlib.sha256(
        json.dumps(
            list(p4ae.TASK_SPECS),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def test_p4ae_exports_c512_five_arm_25_cell_contract():
    assert p4ae.PROFILE_ID == p4ae.PROFILE_IDS["established"]
    assert p4ae.PROFILE_ID.endswith("-c512")
    assert p4ae.MATRIX_ID == p4ae.MATRIX_IDS["established"]
    assert p4ae.CAPACITY_BLOCKS == {"established": 512}
    assert p4ae.USABLE_BLOCKS == {"established": 511}
    assert p4ae.PLANNED_REPEAT_COUNT == 5
    assert p4ae.MATRIX_CELL_COUNT == 25

    expected_modes = {
        p4ae.AWARE_MODE,
        p4ae.STATIC_DAG_MODE,
        p4ae.BLIND_MODE,
        p4ae.CONTINUUM_MODE,
        p4ae.LEASES_OFF_MODE,
    }
    assert set(p4ae.ARM_SEQUENCE) == expected_modes
    assert tuple(p4ae.ARM_ROLES) == (
        "aware",
        "static_dag",
        "capacity_matched_blind",
        "adaptive_continuum",
        "leases_off",
    )
    assert set(p4ae.ARM_ROLES.values()) == {
        "accl_v5_adaptive_headroom_c768",
        "accl_v5_static_dag_c768",
        "accl_v5_adaptive_headroom_criticality_capacity_matched_c768",
        "continuum_v6_adaptive_c768",
        "leases_off_vllm_equivalent",
    }
    assert p4ae.CRITICALITY_TREATMENT_ROLE == "capacity_matched_blind"
    assert set(p4ae.ORDERS) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
    assert all(len(order) == 5 for order in p4ae.ORDERS.values())
    assert all(set(order) == expected_modes for order in p4ae.ORDERS.values())
    for position in range(5):
        assert {order[position] for order in p4ae.ORDERS.values()} == expected_modes


def test_p4ae_exports_six_new_four_way_workflows():
    assert p4ae.BRANCHES_PER_WORKFLOW == 4
    assert p4ae.TOP_K == 1
    assert len(p4ae.TASK_SPECS) == 6
    assert p4ae.SUPERVISOR_ORCHESTRATION_CONTRACT["fanout_turn"] == (
        "ConductResearch",
    ) * 4

    task_ids = [str(task["task_id"]) for task in p4ae.TASK_SPECS]
    phrases = [
        str(phrase)
        for task in p4ae.TASK_SPECS
        for phrase in task["candidate_phrases"]
    ]
    doc_ids = [
        str(doc_id)
        for task in p4ae.TASK_SPECS
        for doc_id in task["candidate_doc_ids"]
    ]
    assert len(set(task_ids)) == 6
    assert len(set(phrases)) == 24
    assert len(set(doc_ids)) == 24
    assert all(len(task["candidate_phrases"]) == 4 for task in p4ae.TASK_SPECS)
    assert all(len(task["candidate_doc_ids"]) == 4 for task in p4ae.TASK_SPECS)

    prior_tasks = (*p4aa.TASK_SPECS, *p4ab.TASK_SPECS, *p4ad.TASK_SPECS)
    prior_task_ids = {str(task["task_id"]) for task in prior_tasks}
    prior_doc_ids = {
        str(doc_id) for task in prior_tasks for doc_id in task["candidate_doc_ids"]
    }
    assert set(task_ids).isdisjoint(prior_task_ids)
    assert set(doc_ids).isdisjoint(prior_doc_ids)


def test_p4ae_arrival_trace_freezes_six_workflows_and_source_hashes():
    trace = json.loads(p4ae.ARRIVAL_TRACE_PATH.read_bytes())
    expected_mcp_hash = hashlib.sha256(
        p4ae.FROZEN_MCP_SCRIPT_PATH.read_bytes()
    ).hexdigest()

    assert trace["schema_version"] == "ml_ttl_p4z_odr_arrival_trace_v1"
    assert trace["dispatch_mode"] == "open_loop"
    assert [row["arrival_index"] for row in trace["arrivals"]] == list(range(6))
    assert [row["offset_ms"] for row in trace["arrivals"]] == [
        0.0,
        25_000.0,
        29_000.0,
        33_000.0,
        37_000.0,
        41_000.0,
    ]
    assert [row["task_id"] for row in trace["arrivals"]] == [
        task["task_id"] for task in p4ae.TASK_SPECS
    ]
    assert trace["frozen_mcp_snapshot_id"] == p4ae.FROZEN_MCP_SNAPSHOT_ID
    assert trace["task_specs_sha256"] == _task_hash()
    assert trace["frozen_mcp_script_sha256"] == expected_mcp_hash


def test_p4ae_frozen_corpus_identifies_all_24_candidate_documents():
    frozen_mcp = _load_frozen_mcp()
    expected_doc_ids = {
        doc_id for task in p4ae.TASK_SPECS for doc_id in task["candidate_doc_ids"]
    }

    assert set(frozen_mcp.DOCS) == expected_doc_ids
    assert len(frozen_mcp.DOCS) == 24
    assert frozen_mcp.CORPUS_SNAPSHOT_ID == p4ae.FROZEN_MCP_SNAPSHOT_ID
    assert frozen_mcp.SEARCH_SCORER_VERSION == p4ae.FROZEN_MCP_SEARCH_SCORER_VERSION
    for task in p4ae.TASK_SPECS:
        for phrase, doc_id in zip(
            task["candidate_phrases"], task["candidate_doc_ids"]
        ):
            ranked = frozen_mcp._rank_documents(phrase, 3)
            assert ranked[0]["doc_id"] == doc_id
            assert float(ranked[0]["score"]) - float(ranked[1]["score"]) >= 0.05
            assert all(
                row["snapshot_id"] == p4ae.FROZEN_MCP_SNAPSHOT_ID for row in ranked
            )
            assert ranked[0]["snippet"].startswith("Metadata only")


def test_p4ae_post_fetch_rubric_has_an_untied_winner_for_every_workflow():
    frozen_mcp = _load_frozen_mcp()
    for task in p4ae.TASK_SPECS:
        scores = []
        for doc_id in task["candidate_doc_ids"]:
            content = frozen_mcp.DOCS[doc_id]["content"]
            tokens = set(re.findall(r"[a-z0-9]+", content.lower()))
            scores.append(
                sum(
                    weight
                    for token, weight in task["rank_terms"].items()
                    if token in tokens
                )
            )
        ordered = sorted(scores, reverse=True)
        assert ordered[0] > ordered[1], (task["task_id"], scores)


def test_p4ae_claim_boundary_and_arm_roles_freeze_the_comparison():
    requirements = " ".join(p4ae.EXPOSURE_REQUIREMENTS).lower()
    boundary = p4ae.CLAIM_BOUNDARY.lower()

    assert "same six-workflow open-loop arrival trace" in requirements
    assert "online-aware and static-dag" in requirements
    assert "release capacity" in requirements
    assert "five c512 arms" in boundary
    assert "q1-q5 cyclic schedule contains 25 cells" in boundary
    assert "leases-off vllm-equivalent reference" in boundary


def test_p4ae_pressure_level_round_trips_established_profile():
    assert p4ae.pressure_level(p4ae.PROFILE_ID) == "established"


def test_p4ae_pressure_level_rejects_unknown_profile():
    with pytest.raises(ValueError, match="unsupported P4ae profile"):
        p4ae.pressure_level("unknown-profile")


def test_p4ae_runner_installs_five_arm_manifest_contract(monkeypatch, tmp_path):
    mutated_names = (
        "ARRIVAL_TRACE_PATH",
        "BASELINE_ARRIVAL_TRACE_SHA256",
        "BASELINE_ARM_ROLES",
        "BASELINE_BASELINE_ARM_KEYS",
        "BASELINE_BOOTSTRAP_SEED",
        "BASELINE_CANDIDATE_ARM_KEY",
        "BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION",
        "BASELINE_CRITICALITY_TREATMENT_ROLE",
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
        "BASELINE_SUMMARY_SCHEMA_VERSION",
        "BARRIER_TIMEOUT_S",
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
        p4z.configure_workload_profile(p4ae.PROFILE_ID)
        manifest = p4z.baseline_matrix_manifest()
        manifest_path = tmp_path / "p4ae-manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        assert p4z.WORKLOAD_PROFILE == p4ae.PROFILE_ID
        assert p4z.BRANCHES_PER_WORKFLOW == 4
        assert p4z.BARRIER_TIMEOUT_S == p4ae.WORKFLOW_DEADLINE_S == 120.0
        assert p4z.TASK_SPECS == p4ae.TASK_SPECS
        assert p4z.BASELINE_MATRIX_MODE_NAMES == p4ae.ARM_SEQUENCE
        assert len(manifest["cells"]) == 25
        assert manifest["arm_roles"] == p4ae.ARM_ROLES
        assert manifest["arm_role_order"] == list(p4ae.ARM_ROLES)
        assert manifest["criticality_treatment_role"] == (
            p4ae.CRITICALITY_TREATMENT_ROLE
        )
        assert manifest["summary_schema_version"] == p4ae.SUMMARY_SCHEMA_VERSION
        assert manifest["candidate_arm_key"] == p4ae.ARM_ROLES["aware"]
        assert manifest["baseline_arm_keys"] == list(p4ae.ARM_ROLES.values())[1:]

        static_mode = p4z.EXPERIMENT_MODES[p4ae.STATIC_DAG_MODE]
        leases_off = p4z.EXPERIMENT_MODES[p4ae.LEASES_OFF_MODE]
        assert static_mode.criticality_source == "static_dag"
        assert static_mode.policy == "selective_episode_v5_adaptive_headroom"
        assert leases_off.retention_contract == p4z.NO_LEASE_VLLM_EQUIVALENT
        assert leases_off.hard_retention_enabled is False
        assert leases_off.program_priority_enabled is False

        first = manifest["cells"][0]
        checks = p4z._baseline_matrix_checks(
            manifest_path,
            p4z.EXPERIMENT_MODES[first["mode"]],
            matrix_id=manifest["matrix_id"],
            repeat_block_id=first["repeat_block_id"],
            arm_position=first["arm_position"],
            order_id=first["order_id"],
        )
        assert all(checks.values()), checks
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)
