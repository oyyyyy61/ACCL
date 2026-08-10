from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ml_ttl import deepresearchbench_odr_canary as canary
from ml_ttl import p4ab_branching_pressure_summary as p4ab_summary
from ml_ttl import p4z_odr_topk_online_value as p4z


def test_canary_freezes_eight_four_way_public_tasks():
    specs = canary.task_specs()

    assert len(specs) == 8
    assert [spec["dataset_id"] for spec in specs] == [
        94,
        89,
        82,
        90,
        100,
        97,
        86,
        78,
    ]
    assert [spec["selection_order"] for spec in specs] == list(range(8))
    assert all(len(spec["candidate_phrases"]) == 4 for spec in specs)
    assert all(len(spec["candidate_doc_ids"]) == 4 for spec in specs)
    assert all(spec["rank_terms"] for spec in specs)


def test_arrival_trace_separates_open_loop_load_from_the_slo():
    payload = canary.arrival_trace_payload()
    specs = canary.task_specs()

    assert payload["trace_id"] == canary.TRACE_ID
    assert payload["dispatch_mode"] == "open_loop"
    assert [row["offset_ms"] for row in payload["arrivals"]] == list(
        canary.ARRIVAL_OFFSETS_MS
    )
    assert [row["task_id"] for row in payload["arrivals"]] == [
        spec["task_id"] for spec in specs
    ]
    assert canary.WORKFLOW_ADMINISTRATIVE_DEADLINE_S == 180.0
    assert canary.SLO_JCT_MS == 75_000
    assert payload["task_specs_sha256"] == p4z._sha256_json(list(specs))


def test_arrival_trace_is_write_once(tmp_path: Path):
    path = tmp_path / "arrival.json"
    payload = canary.write_arrival_trace(path)

    assert json.loads(path.read_text(encoding="utf-8")) == payload
    with pytest.raises(FileExistsError, match="already exists"):
        canary.write_arrival_trace(path)


def test_runner_installs_single_d1_three_arm_manifest(monkeypatch, tmp_path: Path):
    trace_path = tmp_path / "arrival.json"
    trace_path.write_text(
        json.dumps(canary.arrival_trace_payload(), indent=2) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(canary, "ARRIVAL_TRACE_PATH", trace_path)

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
        "PRESSURE_TIMEOUT_S",
        "NODE_REQUEST_OVERRIDES",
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
        manifest = canary.matrix_manifest()

        assert p4z.WORKLOAD_PROFILE == canary.PROFILE_ID
        assert canary.task_specs() == p4z.TASK_SPECS
        assert p4z.BASELINE_MATRIX_MODE_NAMES == canary.ARM_SEQUENCE
        assert p4z.BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE == 512
        assert p4z.PRESSURE_TIMEOUT_S == 180.0
        assert p4z.BARRIER_TIMEOUT_S == 180.0
        assert p4z.BRIEF_MAX_TOKENS == 768
        assert p4z.SUPERVISOR_MAX_TOKENS == 768
        assert p4z.NODE_REQUEST_OVERRIDES["write_research_brief"][
            "max_tokens"
        ] == 768
        assert p4z.NODE_REQUEST_OVERRIDES["supervisor"]["max_tokens"] == 768
        assert p4z.NODE_REQUEST_OVERRIDES["final_report_generation"][
            "max_tokens"
        ] == 1280
        assert manifest["matrix_id"] == canary.MATRIX_ID
        assert manifest["planned_repeat_count"] == 1
        assert manifest["study_role"] == "integration_canary"
        assert manifest["powered_comparison"] is False
        assert manifest["administrative_deadline_s"] == 180.0
        assert manifest["slo_deadline_ms"] == 75_000
        assert manifest["deadline_roles_separate"] is True
        assert len(manifest["cells"]) == 3
        assert [cell["repeat_block_id"] for cell in manifest["cells"]] == [
            "D1",
            "D1",
            "D1",
        ]
        assert [cell["mode"] for cell in manifest["cells"]] == list(
            canary.ARM_SEQUENCE
        )
        assert manifest["candidate_arm_key"] == canary.ARM_ROLES["aware"]
        assert manifest["baseline_arm_keys"] == [
            canary.ARM_ROLES["capacity_matched_blind"],
            canary.ARM_ROLES["adaptive_continuum"],
        ]
        assert manifest["public_workload"]["task_count"] == 8
        assert manifest["public_workload"]["evidence_snapshot_sha256"] == (
            canary.snapshot.EVIDENCE_SNAPSHOT_SHA256
        )
        assert manifest["selector_score_frozen"] is True
        assert manifest["supervisor_max_tokens"] == 768
        assert manifest["brief_max_tokens"] == 768
        assert manifest["final_report_max_tokens"] == 1280
        assert manifest["researcher_tool_choice_contract"] == {
            "mode": "explicit_staged_sequence",
            "sequence": [
                "frozen_search",
                "think_tool",
                "frozen_fetch",
                "ResearchComplete",
            ],
            "applies_identically_to_all_arms": True,
        }
        assert p4ab_summary._arm_role_contract(manifest) == canary.ARM_ROLES

        manifest_path = tmp_path / "matrix.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        first_cell = manifest["cells"][0]
        checks = p4z._baseline_matrix_checks(
            manifest_path,
            p4z.EXPERIMENT_MODES[first_cell["mode"]],
            matrix_id=first_cell["matrix_id"],
            repeat_block_id=first_cell["repeat_block_id"],
            arm_position=first_cell["arm_position"],
            order_id=first_cell["order_id"],
        )
        assert all(checks.values()), checks

        monkeypatch.setattr(p4z, "frozen_mcp_reachable", lambda: True)
        model_path = tmp_path / "model"
        model_path.mkdir()
        monkeypatch.setattr(p4z.p4v, "MODEL_PATH", model_path)
        preflight = p4z.preflight(
            "http://127.0.0.1:8100",
            tmp_path / "results",
            mode=p4z.EXPERIMENT_MODES[first_cell["mode"]],
            repeat_block_id=first_cell["repeat_block_id"],
            matrix_manifest_path=manifest_path,
            matrix_id=first_cell["matrix_id"],
            arm_position=first_cell["arm_position"],
            order_id=first_cell["order_id"],
        )
        assert preflight["passed"] is True, preflight
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_drb_supervisor_fanout_uses_exact_frozen_topics(monkeypatch):
    task = canary.task_specs()[2]
    raw_calls = [
        {
            "name": "ConductResearch",
            "args": {"research_topic": f"{phrase} with model-added scope"},
            "id": f"raw-{index}",
            "type": "tool_call",
        }
        for index, phrase in enumerate(task["candidate_phrases"])
    ]
    monkeypatch.setattr(
        p4z,
        "SUPERVISOR_ORCHESTRATION_CONTRACT",
        dict(canary.SUPERVISOR_ORCHESTRATION_CONTRACT),
    )

    calls, audit = p4z.normalize_p4ab_supervisor_tool_calls(
        workflow_id="drb-workflow",
        task_spec=task,
        turn_index=1,
        raw_tool_calls=raw_calls,
    )

    assert [call["args"]["research_topic"] for call in calls] == list(
        task["candidate_phrases"]
    )
    assert audit["raw_tool_call_count"] == 4
    assert audit["preserved_model_call_count"] == 0
    assert audit["synthesized_call_count"] == 4
    assert audit["canonical_topics_exact"] is True
    assert audit["effective_topics_match_frozen_candidates"] is True


def test_drb_researcher_tool_choice_is_explicit_for_all_four_turns(monkeypatch):
    from langchain_openai import ChatOpenAI

    observed = []

    async def fake_original(model, messages, stop=None, run_manager=None, **kwargs):
        observed.append(dict(kwargs))
        return SimpleNamespace(generations=[])

    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in canary.DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE
    ]
    monkeypatch.setattr(
        p4z,
        "SUPERVISOR_ORCHESTRATION_CONTRACT",
        dict(canary.SUPERVISOR_ORCHESTRATION_CONTRACT),
    )
    monkeypatch.setattr(ChatOpenAI, "_agenerate", fake_original)
    restore = p4z._install_researcher_tool_choice_patch()
    try:
        for turn_index in range(4):
            messages = [SimpleNamespace(type="ai") for _ in range(turn_index)]
            asyncio.run(
                ChatOpenAI._agenerate(
                    SimpleNamespace(),
                    messages,
                    run_manager=SimpleNamespace(
                        metadata={"langgraph_node": "researcher"}
                    ),
                    tools=tools,
                    max_tokens=p4z.RESEARCHER_MAX_TOKENS,
                    tool_choice=p4z.RESEARCHER_TOOL_CHOICE,
                )
            )
    finally:
        restore()

    assert [row["tool_choice"]["function"]["name"] for row in observed] == list(
        canary.DRB_RESEARCHER_TOOL_CHOICE_SEQUENCE
    )
