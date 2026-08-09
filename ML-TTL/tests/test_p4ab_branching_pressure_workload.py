from __future__ import annotations

import asyncio
import importlib.util
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from ml_ttl import p4ab_branching_pressure_workload as p4ab
from ml_ttl import p4z_odr_topk_online_value as p4z


@pytest.fixture(params=("established", "tight"))
def p4ab_profile(monkeypatch, request):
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
    monkeypatch.setattr(p4z, "_baseline_source_hashes", lambda: {"runner": "sha"})
    level = str(request.param)
    p4z.configure_workload_profile(p4ab.PROFILE_IDS[level])
    try:
        yield level
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_p4ab_profile_freezes_heldout_workflows_and_one_pressure_axis(p4ab_profile):
    level = p4ab_profile
    trace = p4z.load_arrival_trace()

    assert p4z.TASK_SPECS == p4ab.TASK_SPECS
    assert len(p4z.TASK_SPECS) == 3
    assert [row["offset_ms"] for row in trace["arrivals"]] == [
        0.0,
        25_000.0,
        25_000.0,
    ]
    assert p4z.BASELINE_SERVER_NUM_GPU_BLOCKS_OVERRIDE == p4ab.CAPACITY_BLOCKS[level]
    assert p4z.BASELINE_RUNTIME_USABLE_BLOCKS == p4ab.USABLE_BLOCKS[level]
    assert p4z.PRESSURE_TIMEOUT_S == 120.0
    assert p4z.FROZEN_MCP_SCRIPT_PATH == p4ab.FROZEN_MCP_SCRIPT_PATH
    assert (
        p4z.SUPERVISOR_ORCHESTRATION_CONTRACT
        == p4ab.SUPERVISOR_ORCHESTRATION_CONTRACT
    )


def test_p4ab_manifest_balances_four_arms_and_records_baseline_provenance(
    p4ab_profile,
):
    level = p4ab_profile
    manifest = p4z.baseline_matrix_manifest()
    cells_by_repeat = defaultdict(list)
    modes_by_position = defaultdict(set)
    for cell in manifest["cells"]:
        cells_by_repeat[cell["repeat_block_id"]].append(cell)
        modes_by_position[cell["arm_position"]].add(cell["mode"])

    expected_modes = {p4ab.AWARE_MODE, *p4ab.BASELINE_MODES}
    assert manifest["matrix_id"] == p4ab.MATRIX_IDS[level]
    assert manifest["planned_repeat_count"] == 4
    assert len(manifest["cells"]) == 16
    assert set(cells_by_repeat) == {"Q1", "Q2", "Q3", "Q4"}
    assert all(
        {cell["mode"] for cell in cells} == expected_modes
        for cells in cells_by_repeat.values()
    )
    assert set(modes_by_position) == {1, 2, 3, 4}
    assert all(modes == expected_modes for modes in modes_by_position.values())
    assert manifest["workflow_administrative_deadline_s"] == 120.0
    assert manifest["server_num_gpu_blocks_override"] == p4ab.CAPACITY_BLOCKS[level]
    assert manifest["supervisor_orchestration_contract"] == (
        p4ab.SUPERVISOR_ORCHESTRATION_CONTRACT
    )
    assert manifest["fixed_baseline_provenance"]["external_sota_claim"] is False
    continuum = manifest["continuum_baseline_provenance"]
    assert continuum["author_source_code_used"] is False
    assert continuum["ttl_strategy"].startswith("per-request ECDF")


def test_p4ab_modes_hold_trigger_budget_fixed_and_adapt_continuum(p4ab_profile):
    aware = p4z.EXPERIMENT_MODES[p4ab.AWARE_MODE]
    blind = p4z.EXPERIMENT_MODES[p4ab.BLIND_MODE]
    continuum = p4z.EXPERIMENT_MODES[p4ab.CONTINUUM_MODE]

    assert aware.adaptive_headroom_max_extra_leases == 1
    assert blind.adaptive_headroom_max_extra_leases == 1
    assert aware.adaptive_headroom_max_extra_blocks == 128
    assert blind.adaptive_headroom_max_extra_blocks == 128
    assert blind.policy == (
        "selective_episode_v5_adaptive_headroom_criticality_blind_deficit_matched"
    )
    assert aware.online_value_enabled is True
    assert blind.online_value_enabled is True
    assert continuum.adaptive_continuum_enabled is True
    assert p4z.adaptive_continuum_tool_name("researcher", 2) == "frozen_fetch"
    assert p4z.adaptive_continuum_tool_name("supervisor", 1) == "ConductResearch"


def test_p4ac_capacity_matched_mode_keeps_v5_score_and_two_block_band(
    p4ab_profile,
):
    level = p4ab_profile
    capacity_matched = p4z.EXPERIMENT_MODES[p4z.CAPACITY_MATCHED_MODE]

    assert capacity_matched.policy == p4z.CAPACITY_MATCHED_POLICY
    assert capacity_matched.adaptive_headroom_max_extra_leases == 1
    assert capacity_matched.adaptive_headroom_max_extra_blocks == 128
    assert p4z.CAPACITY_MATCHED_MODE in p4z.DEVELOPMENT_ONLY_MODE_NAMES

    if level == "established":
        manifest = p4z.development_block_manifest(
            p4z.DEVELOPMENT_CAPACITY_MATCHED_MATRIX_ID
        )
        contract = manifest["capacity_matching_contract"]
        assert contract["max_absolute_reclaimed_block_delta"] == 2
        assert contract["force_alternative_identity_when_available"] is True
        assert contract["fallback_to_aware_when_unavailable"] is True
        assert [cell["mode"] for cell in manifest["cells"]] == [
            p4ab.AWARE_MODE,
            p4z.CAPACITY_MATCHED_MODE,
        ]


def test_p4ab_corpus_identifies_each_candidate_document():
    spec = importlib.util.spec_from_file_location(
        "p4ab_frozen_mcp_test",
        Path(p4ab.FROZEN_MCP_SCRIPT_PATH),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for task in p4ab.TASK_SPECS:
        for phrase, doc_id in zip(
            task["candidate_phrases"], task["candidate_doc_ids"], strict=True
        ):
            ranked = module._rank_documents(phrase, 3)
            assert ranked[0]["doc_id"] == doc_id
            assert float(ranked[0]["score"]) - float(ranked[1]["score"]) >= 0.05


def test_supervisor_orchestration_normalizes_planner_and_fanout_turns():
    task = dict(p4ab.TASK_SPECS[0])
    planner_calls, planner_audit = p4z.normalize_p4ab_supervisor_tool_calls(
        workflow_id="workflow",
        task_spec=task,
        turn_index=0,
        raw_tool_calls=[
            {
                "name": "think_tool",
                "args": {"reflection": "plan"},
                "id": "raw-think",
                "type": "tool_call",
            },
            {
                "name": "ConductResearch",
                "args": {"research_topic": "potable water reuse"},
                "id": "premature",
                "type": "tool_call",
            },
        ],
    )

    assert [call["name"] for call in planner_calls] == ["think_tool"]
    assert planner_calls[0]["id"] == "raw-think"
    assert planner_audit is not None
    assert planner_audit["dropped_model_call_count"] == 1

    fanout_calls, fanout_audit = p4z.normalize_p4ab_supervisor_tool_calls(
        workflow_id="workflow",
        task_spec=task,
        turn_index=1,
        raw_tool_calls=[
            {
                "name": "ConductResearch",
                "args": {
                    "research_topic": "Evaluate potable water reuse in detail."
                },
                "id": "raw-reuse",
                "type": "tool_call",
            }
        ],
    )

    assert [call["name"] for call in fanout_calls] == ["ConductResearch"] * 3
    assert fanout_calls[0]["id"] == "raw-reuse"
    assert [
        task_phrase
        in str(call["args"]["research_topic"]).lower()
        for task_phrase, call in zip(task["candidate_phrases"], fanout_calls, strict=True)
    ] == [True, True, True]
    assert fanout_audit is not None
    assert fanout_audit["preserved_model_call_count"] == 1
    assert fanout_audit["synthesized_call_count"] == 2
    assert fanout_audit["effective_tool_call_count"] == 3


def test_supervisor_orchestration_patch_preserves_gpu_result_telemetry(monkeypatch):
    langchain_openai = pytest.importorskip("langchain_openai")
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    raw_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "ConductResearch",
                "args": {"research_topic": "potable water reuse"},
                "id": "raw-reuse",
                "type": "tool_call",
            }
        ],
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
        },
    )
    raw_result = ChatResult(
        generations=[
            ChatGeneration(
                message=raw_message,
                generation_info={"finish_reason": "tool_calls"},
            )
        ]
    )

    async def raw_generate(*_args, **_kwargs):
        return raw_result

    chat_openai = langchain_openai.ChatOpenAI
    monkeypatch.setattr(chat_openai, "_agenerate", raw_generate)
    monkeypatch.setattr(
        p4z,
        "SUPERVISOR_ORCHESTRATION_CONTRACT",
        dict(p4ab.SUPERVISOR_ORCHESTRATION_CONTRACT),
    )
    tracker = SimpleNamespace(
        workflow_id="workflow",
        program_turns={"workflow:supervisor": 2},
        coordinator=SimpleNamespace(task_spec=dict(p4ab.TASK_SPECS[0])),
    )
    token = p4z.p4w._ACTIVE_TRACKER.set(tracker)
    restore = p4z._install_p4ab_supervisor_fanout_patch()
    try:
        result = asyncio.run(
            chat_openai._agenerate(
                None,
                [],
                run_manager=SimpleNamespace(
                    metadata={"langgraph_node": "supervisor"}
                ),
            )
        )
    finally:
        restore()
        p4z.p4w._ACTIVE_TRACKER.reset(token)

    message = result.generations[0].message
    assert [call["name"] for call in message.tool_calls] == ["ConductResearch"] * 3
    assert message.usage_metadata == raw_message.usage_metadata
    audit = message.additional_kwargs["p4ab_supervisor_orchestration"]
    assert audit["raw_tool_names"] == ["ConductResearch"]
    assert audit["synthesized_call_count"] == 2


def test_adaptive_continuum_tracker_selects_ttl_and_updates_online_history(
    p4ab_profile,
):
    class Control:
        async def tokenize(self, _payload):
            return 1024

    class Model:
        max_tokens = 224

        def _get_request_payload(self, _messages, **_kwargs):
            return {"messages": []}

    class Controller:
        def __init__(self):
            self.observed = []

        def select_ttl_ms(self, **kwargs):
            return 42.0, {"history_source": "tool", "tool_name_seen": kwargs["tool_name"]}

        def observe_tool_duration(self, tool_name, duration_ms):
            self.observed.append((tool_name, duration_ms))

    controller = Controller()
    coordinator = p4z.WorkflowCoordinator("workflow", dict(p4ab.TASK_SPECS[0]))
    tracker = p4z.TopKLeaseTracker(
        Control(),
        Path("/tmp/p4ab-adaptive-test.jsonl"),
        "workflow",
        coordinator,
        p4z.PressureWindow(expected_programs=3),
        request_prefix="test",
        mode=p4z.EXPERIMENT_MODES[p4ab.CONTINUUM_MODE],
        continuum_controller=controller,
        continuum_calibration={"sha256": "calibration-sha"},
    )
    messages = [SimpleNamespace(type="human", content="potable water reuse")]
    run_manager = SimpleNamespace(metadata={"langgraph_node": "researcher"})
    async def exercise():
        first_call = await tracker.prepare(Model(), messages, None, run_manager, {})
        tracker.rows.append(
            {
                "program_id": first_call["program_id"],
                "node": "researcher",
                "turn_index": 0,
                "finish_mono": first_call["submit_mono"],
                "tool_names": ["frozen_search"],
            }
        )
        second_call = await tracker.prepare(Model(), messages, None, run_manager, {})
        return first_call, second_call

    first, second = asyncio.run(exercise())

    assert first["ttl_ms"] == 42.0
    assert first["ttl_decision"]["tool_name"] == "frozen_search"
    assert second["ttl_decision"]["tool_name"] == "think_tool"
    assert second["ttl_decision"]["calibration_sha256"] == "calibration-sha"
    assert controller.observed[0][0] == "frozen_search"
    assert controller.observed[0][1] >= 0.0
