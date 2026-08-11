import asyncio
import copy
import json
import runpy
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from ml_ttl import p4z_odr_topk_online_value as p4z


def _search(scores, first_doc):
    rows = [
        {
            "doc_id": first_doc,
            "score": scores[0],
            "scorer_version": p4z.FROZEN_MCP_SEARCH_SCORER_VERSION,
            "snapshot_id": p4z.FROZEN_MCP_SNAPSHOT_ID,
        },
        {
            "doc_id": "second",
            "score": scores[1],
            "scorer_version": p4z.FROZEN_MCP_SEARCH_SCORER_VERSION,
            "snapshot_id": p4z.FROZEN_MCP_SNAPSHOT_ID,
        },
    ]
    return json.dumps(rows)


def _branch(program_id, rank, search_payload, topic="target topic"):
    return {
        "program_id": program_id,
        "planner_rank": rank,
        "topic": topic,
        "search_payload": search_payload,
        "search_observed_mono": float(rank + 1),
    }


def test_online_signal_uses_only_pre_fetch_fields_and_normalizes_top1():
    branches = [
        _branch("a", 0, _search((8, 3), "flow"), "long duration flow"),
        _branch("b", 1, _search((6, 5), "li"), "lithium safety"),
        _branch("c", 2, _search((4, 4), "sodium"), "sodium cost"),
    ]

    signals = p4z.freeze_online_signals(
        branches, {"long": 3.0, "duration": 2.0, "safety": 1.0}
    )

    assert set(signals) == {"a", "b", "c"}
    assert sum(
        row["critical_probability_proxy"] for row in signals.values()
    ) == pytest.approx(1.0)
    assert (
        signals["a"]["critical_probability_proxy"]
        > signals["b"]["critical_probability_proxy"]
    )
    assert {row["signal_frozen_mono"] for row in signals.values()} == {3.0}
    assert all("fetch" not in key and "selected" not in key for key in signals["a"])


def test_mcp_text_blocks_are_parsed_without_string_surgery():
    payload = [
        {
            "type": "text",
            "text": json.dumps(
                [
                    {"doc_id": "flow", "score": 7},
                    {"doc_id": "li", "score": 2},
                ]
            ),
        }
    ]

    assert p4z._search_features(payload) == (7.0, 5.0, "flow")


def test_fetch_relabel_changes_topk_without_changing_online_signal():
    branches = [
        _branch("a", 0, _search((8, 3), "flow"), "long duration flow"),
        _branch("b", 1, _search((6, 5), "li"), "lithium safety"),
        _branch("c", 2, _search((4, 4), "sodium"), "sodium cost"),
    ]
    before = p4z.freeze_online_signals(branches, {"long": 3.0, "fire": 3.0})
    for branch, content in zip(
        branches,
        ("long duration cycle", "fire risk", "plain evidence"),
        strict=True,
    ):
        branch["fetch_payload"] = json.dumps(
            {"doc_id": branch["program_id"], "content": content}
        )
    selected_before, _ = p4z.select_top_k(
        branches, {"long": 3.0, "duration": 2.0, "fire": 3.0}
    )
    branches[0]["fetch_payload"] = json.dumps(
        {"doc_id": "a", "content": "plain evidence"}
    )
    branches[1]["fetch_payload"] = json.dumps(
        {"doc_id": "b", "content": "long duration fire"}
    )
    selected_after, _ = p4z.select_top_k(
        branches, {"long": 3.0, "duration": 2.0, "fire": 3.0}
    )
    after = p4z.freeze_online_signals(branches, {"long": 3.0, "fire": 3.0})

    assert selected_before == ("a",)
    assert selected_after == ("b",)
    assert before == after


def test_topk_evidence_requires_aligned_unique_documents_and_strict_cutoff():
    branches = [
        {
            "search_top_doc_id": "flow",
            "fetched_doc_id": "flow",
        },
        {"search_top_doc_id": "li", "fetched_doc_id": "li"},
        {
            "search_top_doc_id": "sodium",
            "fetched_doc_id": "sodium",
        },
    ]
    ranking = [
        {"rubric_score": 9.0},
        {"rubric_score": 5.0},
        {"rubric_score": 1.0},
    ]

    valid = p4z.topk_evidence_checks(branches, ranking)
    assert valid["fetch_matches_search_top1"]
    assert valid["candidate_documents_unique"]
    assert valid["topk_cutoff_untied"]

    branches[1]["fetched_doc_id"] = "flow"
    branches[1]["search_top_doc_id"] = "flow"
    ranking[1]["rubric_score"] = 9.0
    invalid = p4z.topk_evidence_checks(branches, ranking)
    assert not invalid["candidate_documents_unique"]
    assert not invalid["topk_cutoff_untied"]


def test_planner_rank_comes_from_frozen_candidate_identity():
    candidates = ("flow batteries", "lithium-ion batteries", "sodium-ion batteries")

    assert p4z._planner_rank("Study sodium-ion batteries first", candidates) == 2
    assert p4z._planner_rank("Study flow batteries first", candidates) == 0
    with pytest.raises(ValueError):
        p4z._planner_rank("Study batteries", candidates)


def test_frozen_mcp_scorer_maps_all_six_candidate_queries_with_margin():
    module = runpy.run_path(str(p4z.FROZEN_MCP_SCRIPT_PATH))
    rank_documents = module["rank_documents"]
    observed = []
    for task in p4z.TASK_SPECS:
        for candidate, expected_doc_id in zip(
            task["candidate_phrases"], task["candidate_doc_ids"], strict=True
        ):
            if task["task_id"] == "grid-long-duration":
                query = (
                    f"Evaluate {candidate} for an 8-12 hour grid-storage "
                    "deployment, focusing on low fire risk, long cycle life, "
                    "and project economics. The research should include "
                    "official, primary, or directly linked sources, and "
                    "prioritize English-language sources unless otherwise "
                    "specified."
                )
            else:
                query = (
                    f"Evaluate the semiconductor strategy of {candidate} "
                    "with respect to leading-edge tool constraints, upstream "
                    "equipment and materials, supply-chain resilience, and "
                    "implementation risk. The research should be detailed and "
                    "specific, including all the mentioned attributes and "
                    "dimensions. Official or primary sources should be "
                    "prioritized where applicable."
                )
            ranked = rank_documents(query, 3)
            assert ranked[0]["doc_id"] == expected_doc_id
            assert ranked[0]["score"] - ranked[1]["score"] >= (
                p4z.MIN_SEARCH_TOP1_MARGIN
            )
            assert all(
                row["scorer_version"] == p4z.FROZEN_MCP_SEARCH_SCORER_VERSION
                and row["snapshot_id"] == p4z.FROZEN_MCP_SNAPSHOT_ID
                for row in ranked
            )
            observed.append(ranked[0]["doc_id"])
    assert len(observed) == 6
    assert len(set(observed)) == 6


def test_prefix_benefit_uses_frozen_p4y_anchors():
    assert p4z.prefix_benefit_ms(32 * 16) == pytest.approx(39.229278)
    assert p4z.prefix_benefit_ms(64 * 16) == pytest.approx(88.360409)
    assert p4z.prefix_benefit_ms(128 * 16) == pytest.approx(185.354940)


def test_pressure_request_suffix_matching_is_exact():
    logical = p4z.PRESSURE_REQUEST_ID

    assert p4z._request_matches(logical, logical)
    assert p4z._request_matches(logical, f"{logical}-abc123")
    assert p4z._request_matches(logical, f"chatcmpl-{logical}")
    assert p4z._request_matches(logical, f"chatcmpl-{logical}-abc123")
    assert not p4z._request_matches(logical, f"{logical}0-abc123")
    assert not p4z._request_matches(logical, f"chatcmpl-{logical}0-abc123")


def test_adaptive_pressure_text_targets_exact_128_block_gap():
    class ExactTokenControl:
        def __init__(self):
            self.payloads = []

        async def tokenize(self, payload):
            self.payloads.append(payload)
            content = payload["messages"][0]["content"]
            return 17 + content.count(" x")

    for free_blocks in (63, 128):
        geometry = p4z.pressure_geometry(free_blocks)
        control = ExactTokenControl()
        _, actual_tokens = asyncio.run(
            p4z._build_pressure_text(control, geometry["target_prompt_tokens"])
        )
        required_blocks = (actual_tokens + 15) // 16

        assert required_blocks == geometry["target_full_blocks"]
        assert required_blocks - free_blocks == p4z.TARGET_RECLAIM_BLOCKS
        assert actual_tokens + 1 <= p4z.MAX_MODEL_LEN
        assert control.payloads
        assert all(
            row["chat_template_kwargs"] == {"enable_thinking": False}
            for row in control.payloads
        )

    with pytest.raises(ValueError):
        p4z.pressure_geometry(129)


def test_control_tokenize_matches_request_chat_template_kwargs():
    class RecordingControl(p4z.p4v.ControlClient):
        def __init__(self):
            self.rows = []

        async def post(self, path, payload=None):
            self.rows.append((path, payload))
            return {"count": 123}

    control = RecordingControl()
    count = asyncio.run(
        control.tokenize(
            {
                "messages": [{"role": "user", "content": "brief"}],
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
        )
    )
    asyncio.run(
        control.tokenize({"messages": [{"role": "user", "content": "default"}]})
    )

    assert count == 123
    assert control.rows[0][0] == "/tokenize"
    assert control.rows[0][1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in control.rows[1][1]


def test_workflow_config_separates_supervisor_and_researcher_token_caps():
    config = p4z._workflow_config("workflow", object())
    remediation_mode = p4z.EXPERIMENT_MODES["v4-action-c768"]
    remediation_config = p4z._workflow_config(
        "workflow-remediation",
        object(),
        compression_max_tokens=remediation_mode.compression_max_tokens,
    )

    assert config["configurable"]["research_model_max_tokens"] == 512
    assert config["configurable"]["compression_model_max_tokens"] == 512
    assert remediation_config["configurable"]["compression_model_max_tokens"] == 768
    assert p4z.NODE_REQUEST_OVERRIDES["supervisor"]["max_tokens"] == 512
    assert p4z.NODE_REQUEST_OVERRIDES["researcher"]["max_tokens"] == 224


def test_compression_remediation_mode_has_distinct_protocol_identity():
    old_mode = p4z.EXPERIMENT_MODES["v4-action"]
    remediation_mode = p4z.EXPERIMENT_MODES["v4-action-c768"]

    assert old_mode.compression_max_tokens == 512
    assert remediation_mode.compression_max_tokens == 768
    assert (
        p4z._experiment_config("http://127.0.0.1:8100", old_mode)[
            "compression_max_tokens"
        ]
        == 512
    )
    assert (
        p4z._experiment_config("http://127.0.0.1:8100", remediation_mode)[
            "compression_max_tokens"
        ]
        == 768
    )
    assert p4z._protocol_conformance_identity(old_mode) == (
        f"{p4z.RUN_ID}:protocol-conformance",
        f"{p4z.PHASE}:protocol-conformance",
    )
    assert p4z._protocol_conformance_identity(remediation_mode) == (
        f"{remediation_mode.run_id}:protocol-conformance",
        f"{remediation_mode.phase}:protocol-conformance",
    )


def test_dependency_wait_mapping_and_absolute_barrier_deadline():
    coordinator = p4z.WorkflowCoordinator(
        "workflow",
        dict(p4z.TASK_SPECS[0]),
        start_mono=100.0,
    )

    assert coordinator.barrier_deadline_mono == 160.0
    assert coordinator.barrier_remaining_s(now=125.0) == 35.0
    with pytest.raises(TimeoutError):
        coordinator.barrier_remaining_s(now=160.0)
    coordinator.set_dispatch_mono(135.0)
    assert coordinator.start_mono == 135.0
    assert coordinator.barrier_deadline_mono == 195.0
    assert p4z.dependency_wait_contract("supervisor", 0, 160.0) == (
        p4z.IMMEDIATE_CHILD_PENDING,
        None,
    )
    assert p4z.dependency_wait_contract("supervisor", 1, 160.0) == (
        p4z.FANOUT_JOIN_PENDING,
        160.0,
    )
    assert p4z.dependency_wait_contract("researcher", 2, 160.0) == (
        p4z.IMMEDIATE_CHILD_PENDING,
        None,
    )
    assert (
        p4z.observed_dependency_wait_class(
            "supervisor",
            ["ConductResearch"] * p4z.BRANCHES_PER_WORKFLOW,
            terminal=False,
        )
        == p4z.FANOUT_JOIN_PENDING
    )
    with pytest.raises(RuntimeError):
        p4z.observed_dependency_wait_class(
            "supervisor",
            ["ConductResearch"],
            terminal=False,
        )
    assert (
        p4z.dependency_wait_upper_bound_mono(
            p4z.IMMEDIATE_CHILD_PENDING,
            event_mono=125.0,
            barrier_deadline_mono=None,
        )
        == 130.0
    )
    params = p4z.build_topk_kv_params(
        program_id="workflow:supervisor",
        program_order=0,
        turn_index=1,
        continuing=True,
        node="supervisor",
        ttl_ms=p4z.SUPERVISOR_TTL_MS,
        prompt_tokens=128,
        trace_file="trace.jsonl",
        critical_weight=1.0,
        initial_latched=True,
        online_signal=None,
        dependency_wait_class=p4z.FANOUT_JOIN_PENDING,
        dependency_wait_deadline_mono=160.0,
    )
    assert params["continuum_hard_lease_dependency_wait_class"] == (
        p4z.FANOUT_JOIN_PENDING
    )
    assert params["continuum_hard_lease_dependency_wait_deadline_mono"] == 160.0


def test_request_telemetry_uses_usage_cache_details_for_computed_tokens():
    result = SimpleNamespace(
        generations=[
            SimpleNamespace(
                message=SimpleNamespace(
                    usage_metadata={
                        "input_tokens": 100,
                        "output_tokens": 7,
                        "input_token_details": {"cache_read": 64},
                    }
                ),
                generation_info={
                    "finish_reason": "length",
                    "kv_transfer_params": {
                        "continuum_scheduler_add_request_mono": 12.5,
                        "continuum_queue_wait_ms": 8.25,
                        "continuum_ttft_ms": 18.0,
                        "continuum_first_token_mono": 12.75,
                        "continuum_last_token_mono": 12.81,
                        "continuum_prior_kv_outcome": "gpu_hit",
                        "continuum_prior_kv_evicted": False,
                        "num_new_local_computed_tokens": 999,
                    },
                },
            )
        ],
        llm_output={},
    )

    telemetry = p4z._request_telemetry(result)

    assert telemetry["cached_prompt_tokens"] == 64
    assert telemetry["computed_prompt_tokens"] == 36
    assert telemetry["queue_wait_ms"] == telemetry["admission_wait_ms"] == 8.25
    assert telemetry["scheduler_add_request_mono"] == 12.5
    assert telemetry["ttft_ms"] == 18.0
    assert telemetry["first_token_mono"] == 12.75
    assert telemetry["last_token_mono"] == 12.81
    assert telemetry["decode_ms"] == pytest.approx(60.0)
    assert telemetry["tpot_ms"] == pytest.approx(10.0)
    assert telemetry["prior_kv_outcome"] == "gpu_hit"
    assert telemetry["truncated"]


def test_nested_branch_config_drops_parent_pregel_runtime():
    callback = object()
    parent_config = {
        "callbacks": [callback],
        "tags": ["parent"],
        "metadata": {
            "langgraph_node": "supervisor_tools",
            "langgraph_step": 3,
            "experiment": "p4z",
        },
        "configurable": {
            "thread_id": "parent-workflow",
            "checkpoint_id": "parent-checkpoint",
            "checkpoint_ns": "parent:supervisor_tools",
            "checkpoint_map": {"parent": "checkpoint"},
            "__pregel_task_id": "parent-task",
            "__pregel_runtime": object(),
            "research_model": "openai:qwen3-8b",
            "max_react_tool_calls": 4,
        },
    }

    isolated = p4z._isolated_branch_config(
        parent_config, "workflow:branch:0123456789ab"
    )

    assert isolated["callbacks"] == [callback]
    assert isolated["tags"] == ["parent"]
    assert isolated["metadata"] == {"experiment": "p4z"}
    assert isolated["configurable"] == {
        "thread_id": "workflow:branch:0123456789ab",
        "research_model": "openai:qwen3-8b",
        "max_react_tool_calls": 4,
    }
    assert isolated["run_name"] == "p4z-branch-0123456789ab"


def test_researcher_tool_choice_patch_requires_a_tool_without_naming_it(monkeypatch):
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
        for name in p4z.RESEARCHER_TOOL_SEQUENCE
    ]
    monkeypatch.setattr(ChatOpenAI, "_agenerate", fake_original)
    restore = p4z._install_researcher_tool_choice_patch()
    try:
        asyncio.run(
            ChatOpenAI._agenerate(
                SimpleNamespace(),
                [],
                run_manager=SimpleNamespace(metadata={"langgraph_node": "researcher"}),
                tools=tools,
                max_tokens=p4z.RESEARCHER_MAX_TOKENS,
            )
        )
    finally:
        restore()

    assert observed == [
        {
            "tools": tools,
            "max_tokens": p4z.RESEARCHER_MAX_TOKENS,
            "tool_choice": p4z.RESEARCHER_TOOL_CHOICE,
        }
    ]


def test_all_odr_model_nodes_are_frozen_to_no_think():
    assert set(p4z.NO_THINK_NODES) == {
        "write_research_brief",
        "supervisor",
        "researcher",
        "compress_research",
        "final_report_generation",
    }
    assert all(
        p4z.NODE_REQUEST_OVERRIDES[node]["chat_template_kwargs"]
        == {"enable_thinking": False}
        for node in p4z.NO_THINK_NODES
    )
    assert (
        p4z.NODE_REQUEST_OVERRIDES["write_research_brief"]["max_tokens"]
        == p4z.BRIEF_MAX_TOKENS
    )
    assert (
        p4z.NODE_REQUEST_OVERRIDES["supervisor"]["max_tokens"]
        == p4z.SUPERVISOR_MAX_TOKENS
        == 512
    )
    assert (
        p4z.NODE_REQUEST_OVERRIDES["researcher"]["max_tokens"]
        == p4z.RESEARCHER_MAX_TOKENS
        == 224
    )
    assert p4z.PROTOCOL_CONCURRENCY_LEVELS == (1, 2, 3, 6)
    assert p4z.RUN_ID.endswith("observe_v6")
    assert p4z.PHASE.endswith("observe-v6")
    assert p4z.PROTOCOL_CONFORMANCE_SCHEMA.endswith("conformance_v6_4")
    assert p4z.RESEARCHER_TOOL_CHOICE == "required"
    assert p4z.RESEARCHER_TOOL_CHOICE_MODE == "required_all_researcher_turns"


def test_source_hashes_bind_hard_lease_and_finish_reason_implementations():
    block_pool = p4z.p4v.VLLM_ROOT / "vllm/v1/core/block_pool.py"
    serving = (
        p4z.p4v.VLLM_ROOT
        / "vllm/entrypoints/openai/chat_completion/serving.py"
    )
    request = p4z.p4v.VLLM_ROOT / "vllm/v1/request.py"

    assert p4z.p4v.source_hash_key(block_pool) in p4z._source_hashes()
    assert p4z.p4v.source_hash_key(serving) in p4z._source_hashes()
    assert p4z.p4v.source_hash_key(request) in p4z._source_hashes()


def _protocol_request(
    sequence,
    node,
    finish_reason,
    output_tokens=40,
    *,
    max_tokens=512,
    program_id="single",
    turn_index=0,
    tool_names=(),
):
    prompt_tokens = 100 + sequence
    benefit_ms = p4z.prefix_benefit_ms(prompt_tokens)
    ttl_ms = p4z.RESEARCHER_TTL_MS if node == "researcher" else p4z.SUPERVISOR_TTL_MS
    row = {
        "sequence": sequence,
        "request_id": f"protocol-{sequence:04d}",
        "node": node,
        "program_id": program_id,
        "turn_index": turn_index,
        "tool_names": list(tool_names),
        "finish_reason": finish_reason,
        "output_tokens": output_tokens,
        "prompt_tokens_local": prompt_tokens,
        "input_tokens": prompt_tokens,
        "submit_mono": float(sequence),
        "finish_mono": float(sequence) + 0.5,
        "prefix_benefit_ms": benefit_ms,
        "lease_contract": {
            "arrival_max_ms": p4z.ARRIVAL_CAP_MS,
            "logical_ttl_ms": ttl_ms,
            "initial_state": "critical_pending",
            "initial_latched": node == "supervisor",
            "critical_path_weight": benefit_ms,
            "policy": p4z.POLICY,
            "episode_min_attempts": p4z.ACTION_FENCE_ATTEMPTS,
            "subset_limit": p4z.SUBSET_LIMIT,
            "run_id": f"{p4z.RUN_ID}:protocol-conformance",
            "phase": f"{p4z.PHASE}:protocol-conformance",
        },
        "effective_request": {
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }
    if node == "researcher" and turn_index in {0, 1}:
        physical_deadline = float(sequence) + 5.65
        row["confirmed_pending_event"] = {
            "state": "confirmed_pending",
            "source": "equal_probe_budget",
            "expected_child_turn_index": turn_index + 1,
            "event_mono": float(sequence) + 0.6,
            "ack_mono": float(sequence) + 0.75,
            "result": {
                "status": "updated",
                "lease_id": f"lease:{program_id}:t{turn_index}",
                "physical_deadline_mono": physical_deadline,
            },
        }
    if node == "researcher":
        row["effective_request"]["tool_choice"] = p4z.RESEARCHER_TOOL_CHOICE
    return row


def _hard_lifecycle_events(
    source_row,
    *,
    run_id,
    phase,
    reason="arrival_admitted",
    lease_id=None,
):
    program_id = source_row["program_id"]
    source_turn = int(source_row["turn_index"])
    child_turn = source_turn + 1
    pending_result = source_row["confirmed_pending_event"]["result"]
    lease_id = lease_id or pending_result["lease_id"]
    acquired_at = float(source_row["finish_mono"])
    renewed_at = float(source_row["sequence"]) + 0.65
    physical_deadline = float(pending_result["physical_deadline_mono"])
    terminal_at = (
        physical_deadline
        if reason == "deadline_expired"
        else float(source_row["sequence"]) + 1.25
    )
    operation_id = f"acquire:{lease_id}"
    terminal_status = "completed" if reason == "deadline_expired" else "cancelled"
    rows = []
    for block_offset in range(2):
        physical_slot = int(source_row["sequence"]) * 10 + block_offset
        generation = int(source_row["sequence"]) + 1
        common = {
            "lease_id": lease_id,
            "owner_request_id": source_row["request_id"],
            "workflow_id": program_id,
            "source_turn_index": source_turn,
            "expected_child_turn_index": child_turn,
            "run_id": run_id,
            "phase": phase,
            "physical_slot": physical_slot,
            "allocation_generation": generation,
            "content_handles": [f"handle:{physical_slot}:{generation}"],
            "acquired_at": acquired_at,
            "aggregate_scope": "lease_set",
        }
        rows.extend(
            [
                {
                    **common,
                    "event_id": f"event:{lease_id}:acquired:{block_offset}",
                    "event_type": "acquired",
                    "timestamp": acquired_at,
                    "deadline": acquired_at + 15.0,
                    "terminal_status": None,
                    "reason": "source_completed",
                    "operation_id": operation_id,
                    "parent_event_id": None,
                    "aggregate_event_id": operation_id,
                },
                {
                    **common,
                    "event_id": f"event:{lease_id}:renewed:{block_offset}",
                    "event_type": "renewed",
                    "timestamp": renewed_at,
                    "deadline": physical_deadline,
                    "terminal_status": None,
                    "reason": "continuation_pending_confirmed",
                    "operation_id": f"renew:{lease_id}",
                    "parent_event_id": operation_id,
                    "aggregate_event_id": f"renew:{lease_id}",
                },
                {
                    **common,
                    "event_id": f"event:{lease_id}:terminal:{block_offset}",
                    "event_type": "terminal",
                    "timestamp": terminal_at,
                    "deadline": physical_deadline,
                    "terminal_status": terminal_status,
                    "reason": reason,
                    "operation_id": f"terminal:{lease_id}",
                    "parent_event_id": operation_id,
                    "aggregate_event_id": f"terminal:{lease_id}",
                },
            ]
        )
    return rows


def _ai(*tool_calls):
    return SimpleNamespace(type="ai", tool_calls=list(tool_calls))


def _tool(name, content):
    return SimpleNamespace(type="tool", name=name, content=content)


def _protocol_fixture(*, early_terminal=False, boundary_hit=False):
    task = dict(p4z.TASK_SPECS[0])
    topics = [
        f"Study {candidate} with the frozen comparison rubric."
        for candidate in task["candidate_phrases"]
    ]
    planning_tracker = SimpleNamespace(
        workflow_id="p4z-v6-protocol-plan-grid-long-duration",
        rows=[
            _protocol_request(1, "write_research_brief", "stop", 120),
            _protocol_request(2, "supervisor", "tool_calls"),
            _protocol_request(3, "supervisor", "tool_calls"),
        ],
        errors=[],
    )
    supervisor_result = {
        "research_brief": "Compare the three frozen candidates.",
        "supervisor_messages": [
            _ai(
                {
                    "name": "think_tool",
                    "args": {"reflection": "plan"},
                }
            ),
            _ai(
                *(
                    {
                        "name": "ConductResearch",
                        "args": {"research_topic": topic},
                    }
                    for topic in topics
                )
            ),
        ],
    }
    researcher_runs = []
    for concurrency in p4z.PROTOCOL_CONCURRENCY_LEVELS:
        workflow_id = f"p4z-v6-protocol-c{concurrency}-grid-long-duration"
        rows = []
        results = []
        sequence = 0
        for rank, topic in enumerate(topics):
            doc_id = task["candidate_doc_ids"][rank]
            program_id = p4z.branch_program_id(workflow_id, topic)
            results.append(
                {
                    "researcher_messages": [
                        _ai(
                            {
                                "name": "frozen_search",
                                "args": {"query": topic},
                            }
                        ),
                        _tool(
                            "frozen_search",
                            _search((8 - rank, 1), doc_id),
                        ),
                        _ai(
                            {
                                "name": "think_tool",
                                "args": {"reflection": "select top result"},
                            }
                        ),
                        _tool("think_tool", "reflection recorded"),
                        _ai(
                            {
                                "name": "frozen_fetch",
                                "args": {"doc_id": doc_id},
                            }
                        ),
                    ]
                }
            )
            for turn_index, tool_name in enumerate(p4z.RESEARCHER_TOOL_SEQUENCE):
                if early_terminal and concurrency == 1 and rank == 0 and turn_index > 0:
                    continue
                sequence += 1
                rows.append(
                    _protocol_request(
                        sequence,
                        "researcher",
                        "tool_calls",
                        (
                            p4z.RESEARCHER_MAX_TOKENS
                            if boundary_hit
                            and concurrency == 2
                            and rank == 0
                            and turn_index == 0
                            else 40 + turn_index
                        ),
                        max_tokens=p4z.RESEARCHER_MAX_TOKENS,
                        program_id=program_id,
                        turn_index=turn_index,
                        tool_names=(tool_name,),
                    )
                )
                if (
                    early_terminal
                    and concurrency == 1
                    and rank == 0
                    and turn_index == 0
                ):
                    rows[-1].pop("confirmed_pending_event")
                    rows[-1]["tool_names"] = []
                    rows[-1]["finish_reason"] = "stop"
                    rows[-1]["online_terminal"] = True
                    rows[-1]["state_event_mono"] = float(sequence) + 0.6
                    rows[-1]["state_result"] = {"status": "released"}
        run_tracker = SimpleNamespace(
            workflow_id=workflow_id,
            run_id=f"{p4z.RUN_ID}:protocol-conformance",
            phase=f"{p4z.PHASE}:protocol-conformance",
            rows=rows,
            errors=[],
        )
        runtime_snapshot = {
            "continuum_hard_admission_observations": [
                {
                    "actual_outcome": "admitted",
                    "probe": {
                        "request_id": f"chatcmpl-{row['request_id']}-suffix",
                        "decision_time": float(row["submit_mono"]) + 0.1,
                        "num_new_local_computed_tokens": 900,
                        "num_new_tokens": 100,
                    },
                }
                for row in rows
                if row["turn_index"] in {1, 2}
            ],
            "continuum_hard_lease_events": [
                event
                for row in rows
                if row["turn_index"] in {0, 1}
                and row.get("confirmed_pending_event") is not None
                for event in _hard_lifecycle_events(
                    row,
                    run_id=f"{p4z.RUN_ID}:protocol-conformance",
                    phase=f"{p4z.PHASE}:protocol-conformance",
                )
            ],
        }
        run = p4z._researcher_protocol_run_evidence(
            task,
            run_tracker,
            topics,
            results,
            concurrency=concurrency,
            observed_peak=concurrency,
            request_interval_peak=concurrency,
            wall_ms=100.0,
            runtime_snapshot=runtime_snapshot,
        )
        run["request_rows"] = rows
        researcher_runs.append(run)
    return task, topics, planning_tracker, supervisor_result, researcher_runs


def test_protocol_evidence_requires_full_prefetch_sequence_at_all_levels():
    task, topics, tracker, supervisor_result, researcher_runs = _protocol_fixture()

    evidence = p4z._protocol_workflow_evidence(
        task, tracker, supervisor_result, researcher_runs
    )

    assert evidence["passed"]
    assert evidence["planner_ranks"] == [0, 1, 2]
    assert evidence["request_nodes"] == {
        "write_research_brief": 1,
        "supervisor": 2,
        "researcher": 36,
    }
    assert [run["concurrency"] for run in evidence["researcher_runs"]] == [
        1,
        2,
        3,
        6,
    ]
    assert all(
        branch["fetch_call_emitted"]
        and branch["fetch_target_matches_search_top1"]
        and not branch["fetch_tool_executed"]
        for run in evidence["researcher_runs"]
        for branch in run["branches"]
    )

    supervisor_result["supervisor_messages"][1] = _ai(
        *reversed(_tool_calls_for_topics(topics))
    )
    swapped = p4z._protocol_workflow_evidence(
        task, tracker, supervisor_result, researcher_runs
    )
    assert not swapped["passed"]
    assert not swapped["checks"]["candidate_order_exact"]


def test_protocol_zero_headroom_is_advisory_after_complete_tool_call():
    task, _topics, tracker, supervisor_result, researcher_runs = _protocol_fixture(
        boundary_hit=True
    )

    evidence = p4z._protocol_workflow_evidence(
        task, tracker, supervisor_result, researcher_runs
    )
    target = next(run for run in researcher_runs if run["concurrency"] == 2)

    assert evidence["passed"]
    assert target["passed"]
    assert target["checks"]["finish_reasons_tool_calls"]
    assert target["checks"]["outputs_positive_and_within_cap"]
    assert target["max_output_tokens"] == p4z.RESEARCHER_MAX_TOKENS
    assert target["min_output_headroom_tokens"] == 0
    assert target["boundary_hit_count"] == 1
    assert target["output_budget"]["status"] == "ADVISORY_ZERO_HEADROOM"
    assert target["output_budget"]["outside_cap_count"] == 0
    assert len(target["output_budget"]["boundary_hits"]) == 1


def test_output_budget_hard_fails_tokens_outside_cap():
    evidence = p4z._output_budget_evidence(
        [{"output_tokens": p4z.RESEARCHER_MAX_TOKENS + 1}],
        p4z.RESEARCHER_MAX_TOKENS,
    )

    assert evidence["status"] == "HARD_FAIL_OUTSIDE_CAP"
    assert evidence["outside_cap_count"] == 1
    assert not evidence["all_outputs_positive_and_within_cap"]


def test_required_tool_output_at_cap_completes_but_length_finish_fails():
    row = {
        "effective_request": {"max_tokens": p4z.RESEARCHER_MAX_TOKENS},
        "finish_reason": "tool_calls",
        "output_tokens": p4z.RESEARCHER_MAX_TOKENS,
    }

    assert p4z._required_tool_outputs_complete(
        [row], expected_count=1, cap_tokens=p4z.RESEARCHER_MAX_TOKENS
    )

    length_finished = {**row, "finish_reason": "length"}
    assert not p4z._required_tool_outputs_complete(
        [length_finished],
        expected_count=1,
        cap_tokens=p4z.RESEARCHER_MAX_TOKENS,
    )


def test_protocol_continuation_gate_rejects_zero_prefix_reuse():
    topic = "Study flow batteries with the frozen comparison rubric."
    workflow_id = "p4z-v6-protocol-c1-grid-long-duration"
    program_id = p4z.branch_program_id(workflow_id, topic)
    rows = [
        _protocol_request(
            turn_index + 1,
            "researcher",
            "tool_calls",
            max_tokens=p4z.RESEARCHER_MAX_TOKENS,
            program_id=program_id,
            turn_index=turn_index,
            tool_names=(tool_name,),
        )
        for turn_index, tool_name in enumerate(p4z.RESEARCHER_TOOL_SEQUENCE)
    ]
    tracker = SimpleNamespace(
        rows=rows,
        run_id=f"{p4z.RUN_ID}:protocol-conformance",
        phase=f"{p4z.PHASE}:protocol-conformance",
    )
    snapshot = {
        "continuum_hard_admission_observations": [
            {
                "actual_outcome": "admitted",
                "probe": {
                    "request_id": f"chatcmpl-{row['request_id']}-suffix",
                    "decision_time": float(row["submit_mono"]) + 0.1,
                    "num_new_local_computed_tokens": 0,
                    "num_new_tokens": 1000,
                },
            }
            for row in rows[1:]
        ],
        "continuum_hard_lease_events": [
            event
            for row in rows[:2]
            for event in _hard_lifecycle_events(
                row,
                run_id=f"{p4z.RUN_ID}:protocol-conformance",
                phase=f"{p4z.PHASE}:protocol-conformance",
            )
        ],
    }

    evidence = p4z._protocol_continuation_evidence(tracker, snapshot)

    assert not evidence["passed"]
    assert not evidence["checks"]["continuation_prefix_majority_reused"]
    assert evidence["checks"]["parent_leases_have_exact_bounded_disposition"]
    assert evidence["all_parent_leases_released_at_admission"]


def _continuation_lifecycle_fixture():
    run_id = f"{p4z.RUN_ID}:protocol-conformance"
    phase = f"{p4z.PHASE}:protocol-conformance"
    rows = []
    observations = []
    events = []
    sequence = 0
    target_source = None
    for program_index in range(p4z.BRANCHES_PER_WORKFLOW):
        program_id = f"protocol-program-{program_index}"
        program_rows = []
        for turn_index, tool_name in enumerate(p4z.RESEARCHER_TOOL_SEQUENCE):
            sequence += 1
            row = _protocol_request(
                sequence,
                "researcher",
                "tool_calls",
                max_tokens=p4z.RESEARCHER_MAX_TOKENS,
                program_id=program_id,
                turn_index=turn_index,
                tool_names=(tool_name,),
            )
            rows.append(row)
            program_rows.append(row)
            if turn_index > 0:
                observations.append(
                    {
                        "actual_outcome": "admitted",
                        "probe": {
                            "request_id": (f"chatcmpl-{row['request_id']}-suffix"),
                            "decision_time": (float(row["submit_mono"]) + 0.1),
                            "num_new_local_computed_tokens": 900,
                            "num_new_tokens": 100,
                        },
                    }
                )
        for source_row in program_rows[:2]:
            reason = (
                "deadline_expired"
                if program_index == 2 and int(source_row["turn_index"]) == 1
                else "arrival_admitted"
            )
            events.extend(
                _hard_lifecycle_events(
                    source_row,
                    run_id=run_id,
                    phase=phase,
                    reason=reason,
                )
            )
            if reason == "deadline_expired":
                target_source = source_row
    tracker = SimpleNamespace(rows=rows, run_id=run_id, phase=phase)
    snapshot = {
        "continuum_hard_admission_observations": observations,
        "continuum_hard_lease_events": events,
    }
    assert target_source is not None
    return tracker, snapshot, target_source


def test_protocol_continuation_gate_accepts_exact_bounded_expiry():
    tracker, snapshot, _target_source = _continuation_lifecycle_fixture()

    evidence = p4z._protocol_continuation_evidence(tracker, snapshot)

    assert evidence["passed"]
    assert evidence["arrival_admitted_edge_count"] == 5
    assert evidence["bounded_expiry_edge_count"] == 1
    assert not evidence["all_parent_leases_released_at_admission"]
    assert evidence["checks"]["continuations_admitted_once"]
    assert evidence["checks"]["parent_leases_have_exact_bounded_disposition"]
    assert all(
        turn["parent_lease"]["physical_block_count"] == 2
        for branch in evidence["branches"]
        for turn in branch["continuation_turns"]
    )


def test_arrival_disposition_uses_admission_decision_before_deadline():
    tracker, original_snapshot, _target_source = _continuation_lifecycle_fixture()
    snapshot = copy.deepcopy(original_snapshot)
    source = tracker.rows[0]
    child = tracker.rows[1]
    lease_id = source["confirmed_pending_event"]["result"]["lease_id"]
    deadline = source["confirmed_pending_event"]["result"]["physical_deadline_mono"]
    for event in snapshot["continuum_hard_lease_events"]:
        if event["lease_id"] == lease_id and event["event_type"] == "terminal":
            event["timestamp"] = deadline + 0.1

    admitted_after_slow_schedule = p4z._protocol_continuation_evidence(
        tracker, snapshot
    )
    assert admitted_after_slow_schedule["passed"]

    child_observation = next(
        row
        for row in snapshot["continuum_hard_admission_observations"]
        if child["request_id"] in row["probe"]["request_id"]
    )
    child_observation["probe"]["decision_time"] = deadline
    at_deadline = p4z._protocol_continuation_evidence(tracker, snapshot)
    assert not at_deadline["passed"]
    assert not at_deadline["checks"]["parent_leases_have_exact_bounded_disposition"]


@pytest.mark.parametrize(
    "corruption",
    (
        "missing",
        "unexpected",
        "second_lease",
        "duplicate_physical",
        "bad_timestamp",
        "wrong_renewal_window",
    ),
)
def test_protocol_continuation_gate_rejects_inexact_disposition(corruption):
    tracker, original_snapshot, target_source = _continuation_lifecycle_fixture()
    snapshot = copy.deepcopy(original_snapshot)
    target_lease = target_source["confirmed_pending_event"]["result"]["lease_id"]
    target_terminal = [
        event
        for event in snapshot["continuum_hard_lease_events"]
        if event["lease_id"] == target_lease and event["event_type"] == "terminal"
    ]
    if corruption == "missing":
        snapshot["continuum_hard_lease_events"] = [
            event
            for event in snapshot["continuum_hard_lease_events"]
            if event not in target_terminal
        ]
    elif corruption == "unexpected":
        for event in target_terminal:
            event["reason"] = "pressure_revoked"
            event["terminal_status"] = "cancelled"
    elif corruption == "second_lease":
        snapshot["continuum_hard_lease_events"].extend(
            _hard_lifecycle_events(
                target_source,
                run_id=tracker.run_id,
                phase=tracker.phase,
                lease_id="lease:unexpected-second-handle",
            )
        )
    elif corruption == "duplicate_physical":
        duplicate = copy.deepcopy(target_terminal[0])
        duplicate["event_id"] += ":duplicate"
        snapshot["continuum_hard_lease_events"].append(duplicate)
    elif corruption == "bad_timestamp":
        target_terminal[0]["timestamp"] = "invalid"
    else:
        for event in snapshot["continuum_hard_lease_events"]:
            if event["lease_id"] == target_lease and event["event_type"] == "renewed":
                event["timestamp"] += 1.0

    evidence = p4z._protocol_continuation_evidence(tracker, snapshot)

    assert not evidence["passed"]
    assert [name for name, passed in evidence["checks"].items() if not passed] == [
        "parent_leases_have_exact_bounded_disposition"
    ]


def test_protocol_continuation_counter_evidence_requires_exact_deltas():
    before_values = {
        key: 20 + index
        for index, key in enumerate(p4z.PROTOCOL_CONTINUATION_COUNTER_EXPECTED)
    }
    after_values = {
        key: before_values[key] + expected
        for key, expected in (p4z.PROTOCOL_CONTINUATION_COUNTER_EXPECTED.items())
    }
    before = {"continuum_hard_admission_snapshot": {"counters": before_values}}
    after = {"continuum_hard_admission_snapshot": {"counters": after_values}}

    exact = p4z._protocol_continuation_counter_evidence(before, after)
    assert exact["passed"]
    assert exact["observed_deltas"] == (p4z.PROTOCOL_CONTINUATION_COUNTER_EXPECTED)

    wrong_after = copy.deepcopy(after)
    wrong_after["continuum_hard_admission_snapshot"]["counters"][
        "hard_arrival_event_late"
    ] += 1
    assert not p4z._protocol_continuation_counter_evidence(before, wrong_after)[
        "passed"
    ]

    missing_before = copy.deepcopy(before)
    missing_before["continuum_hard_admission_snapshot"]["counters"].pop(
        "hard_arrival_event_latched"
    )
    missing = p4z._protocol_continuation_counter_evidence(missing_before, after)
    assert not missing["passed"]
    assert missing["missing_before_keys"] == ["hard_arrival_event_latched"]


def test_protocol_evidence_reports_missing_pending_event_without_crashing():
    _task, _topics, _tracker, _result, researcher_runs = _protocol_fixture(
        early_terminal=True
    )

    run = researcher_runs[0]
    assert not run["passed"]
    assert run["request_count"] == 7
    assert not run["checks"]["request_topology_exact"]
    assert not run["checks"]["request_turns_exact"]
    assert not run["checks"]["finish_reasons_tool_calls"]
    assert not run["checks"]["confirmed_pending_updates_exact"]
    assert not run["checks"]["pending_ack_precedes_child_submit"]
    assert not run["checks"]["continuation_identity_and_reuse_passed"]
    assert run["confirmed_pending_update_count"] == 4
    assert len(run["missing_confirmed_pending_rows"]) == 1
    assert run["missing_confirmed_pending_rows"][0]["turn_index"] == 0
    assert run["missing_confirmed_pending_rows"][0]["node"] == "researcher"
    assert run["missing_confirmed_pending_rows"][0]["online_terminal"]
    assert run["missing_confirmed_pending_rows"][0]["finish_reason"] == "stop"
    assert run["missing_confirmed_pending_rows"][0]["tool_names"] == []
    assert run["missing_confirmed_pending_rows"][0]["state_result_status"] == "released"


def test_protocol_tracker_uses_formal_lease_contract_and_acks_before_child(
    tmp_path,
):
    class FakeControl:
        def __init__(self):
            self.posts = []

        async def tokenize(self, _payload):
            return 1024

        async def post(self, path, payload=None):
            self.posts.append((path, payload))
            return {"status": "updated"}

    class FakeModel:
        max_tokens = p4z.RESEARCHER_MAX_TOKENS

        def _get_request_payload(self, messages, **_kwargs):
            return {"messages": messages}

    async def exercise():
        run_id = f"{p4z.RUN_ID}:protocol-conformance"
        phase = f"{p4z.PHASE}:protocol-conformance"
        control = FakeControl()
        trace_file = tmp_path / "protocol-trace.jsonl"
        tracker = p4z.ProtocolConformanceTracker(
            control,
            trace_file,
            "p4z-v6-protocol-c1-grid-long-duration",
            run_id=run_id,
            phase=phase,
            request_prefix="protocol",
        )
        topic = "Study flow batteries with the frozen comparison rubric."
        messages = [SimpleNamespace(type="human", content=topic)]
        calls = []
        for tool_name in ("frozen_search", "think_tool"):
            call = await tracker.prepare(
                FakeModel(),
                messages,
                None,
                SimpleNamespace(metadata={"langgraph_node": "researcher"}),
                {
                    "max_tokens": p4z.RESEARCHER_MAX_TOKENS,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                },
            )
            expected = p4z.build_topk_kv_params(
                program_id=call["program_id"],
                program_order=0,
                turn_index=call["turn_index"],
                continuing=True,
                node="researcher",
                ttl_ms=p4z.RESEARCHER_TTL_MS,
                prompt_tokens=1024,
                trace_file=str(trace_file),
                critical_weight=p4z.prefix_benefit_ms(1024),
                initial_latched=False,
                online_signal=None,
                run_id=run_id,
                phase=phase,
            )
            expected["continuum_client_submit_mono"] = call["submit_mono"]
            assert call["kv_transfer_params"] == expected
            result = SimpleNamespace(
                generations=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            tool_calls=[{"name": tool_name}],
                            usage_metadata={
                                "input_tokens": 1024,
                                "output_tokens": 40,
                            },
                        ),
                        generation_info={"finish_reason": "tool_calls"},
                    )
                ]
            )
            await tracker.finish(call, result)
            calls.append(call)
        return control, tracker, calls

    control, tracker, calls = asyncio.run(exercise())

    assert [path for path, _payload in control.posts] == [
        "/accl-control/continuation-state",
        "/accl-control/continuation-state",
    ]
    assert all(
        payload["state"] == "confirmed_pending" for _path, payload in control.posts
    )
    assert (
        tracker.rows[0]["confirmed_pending_event"]["ack_mono"]
        <= calls[1]["submit_mono"]
    )
    assert tracker.rows[0]["lease_contract"]["initial_latched"] is False
    assert tracker.rows[0]["lease_contract"]["logical_ttl_ms"] == (
        p4z.RESEARCHER_TTL_MS
    )


def test_protocol_tracker_early_terminal_emits_no_pending_update(tmp_path):
    class FakeControl:
        def __init__(self):
            self.posts = []

        async def post(self, path, payload=None):
            self.posts.append((path, payload))
            return {"status": "released"}

    control = FakeControl()
    tracker = p4z.ProtocolConformanceTracker(
        control,
        tmp_path / "protocol-terminal.jsonl",
        "p4z-v6-protocol-c3-grid-long-duration",
        run_id=f"{p4z.RUN_ID}:protocol-conformance",
        phase=f"{p4z.PHASE}:protocol-conformance",
        request_prefix="protocol",
    )
    call = {
        "sequence": 1,
        "node": "researcher",
        "program_id": "grid:branch:early-terminal",
        "turn_index": 0,
        "continuing": True,
        "prefix_benefit_ms": p4z.prefix_benefit_ms(1024),
        "prompt_tokens_local": 1024,
        "submit_mono": 1.0,
        "request_id": "protocol-0001",
    }
    result = SimpleNamespace(
        generations=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[],
                    usage_metadata={
                        "input_tokens": 1024,
                        "output_tokens": 3,
                    },
                ),
                generation_info={"finish_reason": "stop"},
            )
        ]
    )

    asyncio.run(tracker.finish(call, result))

    assert len(control.posts) == 1
    path, payload = control.posts[0]
    assert path == "/accl-control/continuation-state"
    assert payload["state"] == "terminal_confirmed"
    assert tracker.rows[0]["online_terminal"]
    assert tracker.rows[0]["state_result"]["status"] == "released"
    assert "confirmed_pending_event" not in tracker.rows[0]


def _tool_calls_for_topics(topics):
    return [
        {
            "name": "ConductResearch",
            "args": {"research_topic": topic},
        }
        for topic in topics
    ]


def test_router_applies_node_override_before_tracker_prepare(monkeypatch):
    from langchain_openai import ChatOpenAI

    observed = {}

    async def fake_original(model, messages, stop=None, run_manager=None, **kwargs):
        observed["request_kwargs"] = kwargs
        return SimpleNamespace(generations=[])

    class FakeTracker:
        async def prepare(self, model, messages, stop, run_manager, kwargs):
            observed["prepare_kwargs"] = kwargs
            return {
                "kv_transfer_params": {"mode": "test"},
                "request_id": "request-1",
            }

        async def finish(self, call, result):
            observed["finished"] = True

        def fail(self, call, error):
            raise AssertionError(f"unexpected failure: {error}")

    monkeypatch.setattr(ChatOpenAI, "_agenerate", fake_original)
    restore = p4z.p4w.install_chat_router_patch(p4z.NODE_REQUEST_OVERRIDES)
    token = p4z.p4w._ACTIVE_TRACKER.set(FakeTracker())
    try:
        asyncio.run(
            ChatOpenAI._agenerate(
                SimpleNamespace(extra_body={"preserved": "yes"}),
                [],
                run_manager=SimpleNamespace(
                    metadata={"langgraph_node": "write_research_brief"}
                ),
            )
        )
    finally:
        p4z.p4w._ACTIVE_TRACKER.reset(token)
        restore()

    prepared = observed["prepare_kwargs"]
    requested = observed["request_kwargs"]
    assert prepared["max_tokens"] == p4z.BRIEF_MAX_TOKENS
    assert prepared["extra_body"] == {
        "preserved": "yes",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert requested["max_tokens"] == p4z.BRIEF_MAX_TOKENS
    assert requested["extra_body"]["preserved"] == "yes"
    assert requested["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert requested["extra_body"]["kv_transfer_params"] == {"mode": "test"}
    assert requested["extra_body"]["request_id"] == "request-1"
    assert observed["finished"]


def test_router_preserves_top_level_kv_transfer_telemetry(monkeypatch):
    from langchain_openai import ChatOpenAI

    def fake_create(_model, _response, generation_info=None):
        return SimpleNamespace(
            llm_output={},
            generations=[SimpleNamespace(generation_info=dict(generation_info or {}))],
        )

    monkeypatch.setattr(ChatOpenAI, "_create_chat_result", fake_create)
    restore = p4z.p4w.install_chat_router_patch()
    try:
        result = ChatOpenAI._create_chat_result(
            SimpleNamespace(),
            {
                "kv_transfer_params": {
                    "continuum_queue_wait_ms": 4.5,
                    "continuum_ttft_ms": 12.0,
                    "continuum_first_token_mono": 10.25,
                    "continuum_last_token_mono": 10.5,
                }
            },
        )
    finally:
        restore()

    expected = {
        "continuum_queue_wait_ms": 4.5,
        "continuum_ttft_ms": 12.0,
        "continuum_first_token_mono": 10.25,
        "continuum_last_token_mono": 10.5,
    }
    assert result.llm_output["kv_transfer_params"] == expected
    assert result.generations[0].generation_info["kv_transfer_params"] == expected


def test_tracker_cleanup_releases_pending_dependency_once():
    class FakeControl:
        def __init__(self):
            self.calls = []

        async def post(self, path, payload=None):
            self.calls.append((path, payload))
            if payload["state"] == "terminal_confirmed":
                return {"status": "released"}
            return {
                "status": "updated",
                "renewal_target_deadline_mono": payload[
                    "dependency_wait_upper_bound_mono"
                ],
            }

    async def exercise():
        control = FakeControl()
        coordinator = p4z.WorkflowCoordinator("wf", dict(p4z.TASK_SPECS[0]))
        tracker = p4z.TopKLeaseTracker(
            control,
            Path("trace.jsonl"),
            "wf",
            coordinator,
            p4z.PressureWindow(expected_programs=6),
            request_prefix="test",
        )
        pending = await tracker._state_update(
            program_id="wf:supervisor",
            expected_child_turn_index=1,
            state="confirmed_pending",
            critical_path_weight=1.0,
            source="test",
            cause="adjacent_child_pending",
            dependency_wait_class=p4z.IMMEDIATE_CHILD_PENDING,
        )
        await tracker.cleanup(cause="error", source="test_finally")
        await tracker.cleanup(cause="error", source="test_finally")
        return control, tracker, pending

    control, tracker, pending = asyncio.run(exercise())

    assert len(control.calls) == 2
    assert (
        pending["effective_wait_deadline_mono"]
        == (pending["dependency_wait_upper_bound_mono"])
    )
    assert tracker.state_events[-2]["cause"] == "error"
    assert tracker.state_events[-1]["state"] == "cleanup_complete"
    assert tracker.state_events[-1]["cause"] == "error"


def test_execute_writes_manifest_before_canary_failure(tmp_path, monkeypatch):
    conformance_path = tmp_path / "conformance.json"
    conformance_path.write_text(
        json.dumps(
            {
                "schema_version": p4z.PROTOCOL_CONFORMANCE_SCHEMA,
                "passed": True,
                "checks": {"workflow_protocols_passed": True},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(p4z, "RUN_ID", "p4z-test-manifest")
    monkeypatch.setattr(
        p4z,
        "preflight",
        lambda *args, **kwargs: {
            "passed": True,
            "checks": {},
            "conformance_sha256": "conformance-sha",
        },
    )
    monkeypatch.setattr(p4z, "_source_hashes", lambda: {"source.py": "sha"})

    async def fail_canary(server_url, run_dir):
        assert (run_dir / "manifest.json").is_file()
        assert (run_dir / "source_hashes.json").is_file()
        assert (run_dir / "command.txt").is_file()
        raise RuntimeError("expected canary failure")

    monkeypatch.setattr(p4z, "run_canary", fail_canary)

    with pytest.raises(RuntimeError, match="expected canary failure"):
        p4z.execute(
            "http://127.0.0.1:8100",
            tmp_path,
            "python p4z --execute",
            conformance_path,
        )

    run_dir = tmp_path / "p4z-test-manifest"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    failure = json.loads((run_dir / "failure.json").read_text())
    assert manifest["config"]["node_request_overrides"] == (p4z.NODE_REQUEST_OVERRIDES)
    assert manifest["schema_version"] == "ml_ttl_p4z_manifest_v6"
    assert manifest["config"]["supervisor_max_tokens"] == 512
    assert manifest["config"]["researcher_max_tokens"] == 224
    assert manifest["config"]["researcher_tool_choice"] == (p4z.RESEARCHER_TOOL_CHOICE)
    assert manifest["config"]["researcher_tool_choice_mode"] == (
        p4z.RESEARCHER_TOOL_CHOICE_MODE
    )
    assert manifest["config"]["protocol_concurrency_levels"] == [1, 2, 3, 6]
    assert "full pre-fetch researcher sequence" in manifest["claim_boundary"]
    assert manifest["source_hashes"] == {"source.py": "sha"}
    assert manifest["protocol_conformance"]["schema_version"] == (
        p4z.PROTOCOL_CONFORMANCE_SCHEMA
    )
    assert (run_dir / "protocol_conformance.json").is_file()
    assert failure["manifest_sha256"]


def test_nonterminal_supervisor_confirms_next_continuation():
    class FakeControl:
        def __init__(self):
            self.calls = []

        async def post(self, path, payload=None):
            self.calls.append((path, payload))
            return {"status": "updated"}

    control = FakeControl()
    coordinator = p4z.WorkflowCoordinator("wf", dict(p4z.TASK_SPECS[0]))
    tracker = p4z.TopKLeaseTracker(
        control,
        Path("trace.jsonl"),
        "wf",
        coordinator,
        p4z.PressureWindow(expected_programs=6),
        request_prefix="test",
    )
    message = SimpleNamespace(
        tool_calls=[{"name": "think_tool"}],
        usage_metadata={},
    )
    result = SimpleNamespace(
        generations=[
            SimpleNamespace(message=message, generation_info={"finish_reason": "stop"})
        ]
    )
    call = {
        "node": "supervisor",
        "turn_index": 0,
        "program_id": "wf:supervisor",
        "prefix_benefit_ms": 123.0,
        "submit_mono": 0.0,
    }

    asyncio.run(tracker.finish(call, result))

    assert len(control.calls) == 1
    path, payload = control.calls[0]
    assert path == "/accl-control/continuation-state"
    assert payload["expected_child_turn_index"] == 1
    assert payload["state"] == "confirmed_pending"
    assert payload["critical_path_weight"] == 123.0
    assert tracker.state_events[0]["source"] == "supervisor_continuation"
    assert tracker.rows[-1]["state_event"] == tracker.state_events[0]


def test_dependency_lifecycle_mode_changes_only_the_lifecycle_flag():
    current = p4z.EXPERIMENT_MODES["accl-v5-adaptive-headroom-c768"]
    lifecycle = p4z.EXPERIMENT_MODES[p4z.DEPENDENCY_LIFECYCLE_MODE]

    assert lifecycle.dependency_lifecycle_enabled is True
    assert current.dependency_lifecycle_enabled is False
    assert replace(
        lifecycle,
        name=current.name,
        run_id=current.run_id,
        phase=current.phase,
        dependency_lifecycle_enabled=False,
    ) == current


def test_dependency_lifecycle_defers_then_promotes_fanout_lease():
    class FakeControl:
        def __init__(self):
            self.calls = []

        async def post(self, path, payload=None):
            self.calls.append((path, payload))
            return {"status": "updated"}

    async def exercise():
        control = FakeControl()
        coordinator = p4z.WorkflowCoordinator(
            "wf",
            dict(p4z.TASK_SPECS[0]),
            expected_branches=4,
            top_k=1,
        )
        tracker = p4z.TopKLeaseTracker(
            control,
            Path("trace.jsonl"),
            "wf",
            coordinator,
            p4z.PressureWindow(expected_programs=4),
            request_prefix="test",
            mode=p4z.EXPERIMENT_MODES[p4z.DEPENDENCY_LIFECYCLE_MODE],
        )
        result = SimpleNamespace(
            generations=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[
                            {"name": "ConductResearch"} for _ in range(4)
                        ],
                        usage_metadata={},
                    ),
                    generation_info={"finish_reason": "tool_calls"},
                )
            ]
        )
        parent_call = {
            "node": "supervisor",
            "turn_index": 1,
            "program_id": "wf:supervisor",
            "prefix_benefit_ms": 123.0,
            "submit_mono": time.monotonic(),
            "continuing": True,
            "dependency_wait_class": p4z.FANOUT_JOIN_PENDING,
            "dependency_wait_deadline_mono": coordinator.barrier_deadline_mono,
        }
        await tracker.finish(parent_call, result)

        tracker.program_turns["wf:supervisor"] = 2

        async def prompt_tokens(*_args):
            return 128

        tracker._prompt_tokens = prompt_tokens
        child_call = await tracker.prepare(
            SimpleNamespace(max_tokens=64),
            [],
            None,
            SimpleNamespace(metadata={"langgraph_node": "supervisor"}),
            {},
        )
        return control, tracker, child_call

    control, tracker, child_call = asyncio.run(exercise())

    assert [payload["state"] for _path, payload in control.calls] == [
        "critical_pending",
        "confirmed_pending",
    ]
    deferred, promoted = tracker.state_events
    assert deferred["source"] == "supervisor_fanout_deferred"
    assert promoted["source"] == "fanout_join_ready"
    assert promoted["cause"] == "fanout_join_closed"
    assert child_call["dependency_lifecycle_event"] == promoted
    assert promoted["ack_mono"] <= child_call["submit_mono"]
    assert tracker.pending_dependencies[("wf:supervisor", 2)] == promoted


def test_scheduler_drain_snapshots_are_merged_without_duplicate_events():
    first = {
        "used_blocks": 100,
        "continuum_hard_lease_events": [
            {"event_id": "event-1", "event_type": "acquired"}
        ],
        "continuum_hard_admission_observations": [
            {"probe": {"attempt_id": "attempt-1"}}
        ],
    }
    final = {
        "used_blocks": 0,
        "continuum_hard_lease_events": [
            {"event_id": "event-1", "event_type": "acquired"},
            {"event_id": "event-2", "event_type": "terminal"},
        ],
        "continuum_hard_admission_observations": [
            {"probe": {"attempt_id": "attempt-2"}}
        ],
    }

    merged = p4z._merge_scheduler_snapshots([first, final])

    assert merged["used_blocks"] == 0
    assert [row["event_id"] for row in merged["continuum_hard_lease_events"]] == [
        "event-1",
        "event-2",
    ]
    assert len(merged["continuum_hard_admission_observations"]) == 2


def test_natural_monitor_keeps_draining_after_first_exposure():
    workflows_done = asyncio.Event()
    observation = {
        "actual_outcome": "kv_blocked",
        "probe": {
            "attempt_id": "attempt-1",
            "request_id": "chatcmpl-p4z-w0-0001",
            "decision_time": 10.0,
            "subset_enumeration_complete": True,
            "counterfactual": {"kv_admission_flip": True},
            "subset_counterfactuals": [{"counterfactual": {"kv_admission_flip": True}}],
        },
    }
    snapshots = [
        {
            "used_blocks": 2,
            "continuum_hard_lease_events": [
                {"event_id": "event-1", "event_type": "acquired"}
            ],
            "continuum_hard_admission_observations": [observation],
            "continuum_v6_pressure_actions": [{"action_id": "action-1"}],
        },
        {
            "used_blocks": 0,
            "continuum_hard_lease_events": [
                {"event_id": "event-2", "event_type": "terminal"}
            ],
            "continuum_hard_admission_observations": [
                {"probe": {"attempt_id": "attempt-2"}}
            ],
            "continuum_v6_pressure_actions": [{"action_id": "action-2"}],
        },
    ]

    class FakeControl:
        def __init__(self):
            self.calls = 0

        async def get(self, path):
            assert path == "/accl-control/snapshot"
            snapshot = snapshots[self.calls]
            self.calls += 1
            if self.calls == len(snapshots):
                workflows_done.set()
            return snapshot

    pressure_window = p4z.PressureWindow(expected_programs=1)
    natural_capture = {}
    captures = []
    started = p4z.time.monotonic()

    asyncio.run(
        p4z._run_natural_snapshot_monitor(
            FakeControl(),
            p4z.EXPERIMENT_MODES["fixed-observe-c768"],
            ("p4z-w0",),
            pressure_window,
            natural_capture,
            captures,
            workflows_done,
            started=started,
            target_deadline=started + 1.0,
            target_poll_s=0.001,
            telemetry_drain_interval_s=0.001,
        )
    )

    assert len(captures) == 2
    assert natural_capture["attempt_id"] == "attempt-1"
    assert natural_capture["post_exposure_drain_capture_count"] == 1
    assert natural_capture["telemetry_drain_interval_s"] == 0.001
    assert natural_capture["telemetry_drain_completed_mono"] >= started
    assert [
        event["event_id"]
        for event in natural_capture["decision_snapshot"]["continuum_hard_lease_events"]
    ] == ["event-1"]
    merged = p4z._merge_scheduler_snapshots(captures)
    assert [event["event_id"] for event in merged["continuum_hard_lease_events"]] == [
        "event-1",
        "event-2",
    ]
    assert [
        row["probe"]["attempt_id"]
        for row in merged["continuum_hard_admission_observations"]
    ] == ["attempt-1", "attempt-2"]
    assert [row["action_id"] for row in merged["continuum_v6_pressure_actions"]] == [
        "action-1",
        "action-2",
    ]


def test_natural_monitor_keeps_draining_after_target_deadline():
    workflows_done = asyncio.Event()
    snapshots = [
        {
            "used_blocks": 2,
            "continuum_hard_lease_events": [
                {"event_id": "event-before-deadline", "event_type": "acquired"}
            ],
            "continuum_hard_admission_observations": [],
            "continuum_v6_pressure_actions": [],
        },
        {
            "used_blocks": 0,
            "continuum_hard_lease_events": [
                {"event_id": "event-later-wave", "event_type": "terminal"}
            ],
            "continuum_hard_admission_observations": [],
            "continuum_v6_pressure_actions": [],
        },
    ]

    class FakeControl:
        def __init__(self):
            self.calls = 0

        async def get(self, path):
            assert path == "/accl-control/snapshot"
            snapshot = snapshots[self.calls]
            self.calls += 1
            if self.calls == len(snapshots):
                workflows_done.set()
            return snapshot

    pressure_window = p4z.PressureWindow(expected_programs=1)
    natural_capture = {}
    captures = []
    started = p4z.time.monotonic()

    asyncio.run(
        p4z._run_natural_snapshot_monitor(
            FakeControl(),
            p4z.EXPERIMENT_MODES["fixed-observe-c768"],
            ("p4z-w0",),
            pressure_window,
            natural_capture,
            captures,
            workflows_done,
            started=started,
            target_deadline=started - 1.0,
            target_poll_s=0.001,
            telemetry_drain_interval_s=0.001,
        )
    )

    assert len(captures) == 2
    assert natural_capture["target_absent"] is True
    assert natural_capture["post_exposure_drain_capture_count"] == 0
    assert natural_capture["post_target_deadline_drain_capture_count"] == 1
    assert natural_capture["target_search_closed_mono"] >= started
    assert natural_capture["telemetry_drain_completed_mono"] >= started
    assert [
        event["event_id"]
        for event in natural_capture["decision_snapshot"]["continuum_hard_lease_events"]
    ] == ["event-before-deadline"]
    merged = p4z._merge_scheduler_snapshots(captures)
    assert [event["event_id"] for event in merged["continuum_hard_lease_events"]] == [
        "event-before-deadline",
        "event-later-wave",
    ]


def test_target_probe_reads_scheduler_geometry_from_canonical_fields():
    lease_ids = [f"lease-{index}" for index in range(6)]
    subset = {
        "lease_ids": lease_ids[:2],
        "arrived_lease_count": 0,
        "confirmed_pending_lease_count": 0,
        "critical_pending_lease_count": 2,
        "critical_path_weight": 4.0,
        "remaining_horizon_token_ms": 1.0,
        "logical_ttl_token_ms": 1.0,
        "retained_tokens": 960,
        "counterfactual": {
            "kv_admission_flip": True,
            "marginal_reclaimable_blocks": 60,
        },
    }
    coordinators = [
        {
            "selected_program_ids": ["program-0"],
            "decision_mono": 20.0,
            "branches": [{"program_id": f"program-{index}"} for index in range(6)],
        }
    ]
    snapshot = {
        "continuum_hard_lease_events": [
            {
                "event_type": "acquired",
                "lease_id": lease_id,
                "workflow_id": f"program-{index}",
                "source_turn_index": 2,
                "expected_child_turn_index": 3,
            }
            for index, lease_id in enumerate(lease_ids)
        ],
        "continuum_hard_admission_observations": [
            {
                "actual_outcome": "kv_blocked",
                "probe": {
                    "request_id": f"chatcmpl-{p4z.PRESSURE_REQUEST_ID}-suffix",
                    "decision_time": 10.0,
                    "required_reclaim_blocks": 128,
                    "num_new_local_computed_tokens": 0,
                    "num_new_tokens": 3055,
                    "lease_ids": lease_ids,
                    "subset_enumeration_complete": True,
                    "counterfactual": {
                        "kv_admission_flip": True,
                        "free_blocks_now": 63,
                        "full_available_blocks_now": 63,
                        "step_available_blocks_now": 63,
                        "full_required_blocks_now": 191,
                        "step_required_blocks_now": 191,
                        "prefix_hit_blocks": 0,
                        "candidate_overlap_blocks": 0,
                        "watermark_blocks": 0,
                        "reserved_blocks": 0,
                        "full_gate_enabled": True,
                        "blocking_gates_now": ["full", "step"],
                    },
                    "subset_counterfactuals": [subset],
                    "critical_path_selected_subset_lease_ids": lease_ids[:2],
                    "expected_loss_selected_subset_lease_ids": lease_ids[:2],
                    "selected_subset_lease_ids": lease_ids[:2],
                    "revocation_policy": p4z.POLICY,
                    "episode_attempt_index": 1,
                    "progress_fallback_applied": False,
                    "revoked_lease_ids": [],
                    "revocation_applied": False,
                },
            }
        ],
    }

    observed = p4z.analyze_target_probe(snapshot, p4z.PRESSURE_REQUEST_ID, coordinators)

    assert observed["required_reclaim_blocks"] == 128
    assert observed["num_new_local_computed_tokens"] == 0
    assert observed["num_new_tokens"] == 3055
    assert observed["free_blocks_now"] == 63
    assert observed["full_available_blocks_now"] == 63
    assert observed["step_available_blocks_now"] == 63
    assert observed["full_required_blocks_now"] == 191
    assert observed["step_required_blocks_now"] == 191
    assert observed["prefix_hit_blocks"] == 0
    assert observed["candidate_overlap_blocks"] == 0
    assert observed["watermark_blocks"] == 0
    assert observed["reserved_blocks"] == 0
    assert observed["full_gate_enabled"]
    assert observed["blocking_gates_now"] == ["full", "step"]
    assert len(observed["candidate_branch_program_ids"]) == 6
    assert len(observed["conditional_candidate_lease_ids"]) == 6
    assert observed["runtime_v4_matches_replay"]
    assert observed["runtime_v5_matches_replay"]
    assert observed["runtime_selected_matches_v5"]


def test_target_probe_rejects_scheduler_decision_after_topk():
    lease_ids = [f"lease-{index}" for index in range(6)]
    coordinators = [
        {
            "selected_program_ids": ["program-0"],
            "decision_mono": 9.0,
            "branches": [{"program_id": f"program-{index}"} for index in range(6)],
        }
    ]
    snapshot = {
        "continuum_hard_lease_events": [
            {
                "event_type": "acquired",
                "lease_id": lease_id,
                "workflow_id": f"program-{index}",
                "source_turn_index": 2,
                "expected_child_turn_index": 3,
            }
            for index, lease_id in enumerate(lease_ids)
        ],
        "continuum_hard_admission_observations": [
            {
                "actual_outcome": "kv_blocked",
                "probe": {
                    "request_id": f"chatcmpl-{p4z.PRESSURE_REQUEST_ID}-suffix",
                    "decision_time": 10.0,
                    "lease_ids": lease_ids,
                    "subset_enumeration_complete": True,
                    "counterfactual": {"kv_admission_flip": True},
                    "subset_counterfactuals": [
                        {
                            "lease_ids": lease_ids[:2],
                            "arrived_lease_count": 0,
                            "confirmed_pending_lease_count": 0,
                            "critical_pending_lease_count": 2,
                            "critical_path_weight": 1.0,
                            "remaining_horizon_token_ms": 1.0,
                            "logical_ttl_token_ms": 1.0,
                            "retained_tokens": 1,
                            "counterfactual": {"kv_admission_flip": True},
                        }
                    ],
                },
            }
        ],
    }

    assert (
        p4z.analyze_target_probe(snapshot, p4z.PRESSURE_REQUEST_ID, coordinators)
        is None
    )


def test_arrival_trace_matches_frozen_workflow_contract():
    trace = p4z.load_arrival_trace()

    assert trace["dispatch_mode"] == "open_loop"
    assert trace["seed"] == p4z.SEED
    assert [row["task_id"] for row in trace["arrivals"]] == [
        task["task_id"] for task in p4z.TASK_SPECS
    ]
    assert trace["sha256"] == p4z.p4v._sha256(p4z.ARRIVAL_TRACE_PATH)


def test_first_natural_target_respects_observe_and_action_modes():
    def observation(decision, outcome, *, applied=False, request="p4z-w0-0001"):
        return {
            "actual_outcome": outcome,
            "prediction_consistent": True,
            "probe": {
                "attempt_id": f"attempt-{decision}",
                "request_id": request,
                "decision_time": decision,
                "subset_enumeration_complete": True,
                "counterfactual": {"kv_admission_flip": True},
                "subset_counterfactuals": [
                    {
                        "lease_ids": ["lease-1"],
                        "counterfactual": {"kv_admission_flip": True},
                    }
                ],
                "revocation_applied": applied,
                "revoked_marginal_reclaimable_blocks": 8 if applied else 0,
            },
        }

    snapshot = {
        "continuum_hard_admission_observations": [
            observation(1.0, "kv_blocked", request=p4z.PRESSURE_REQUEST_ID),
            observation(2.0, "kv_blocked"),
            observation(3.0, "admitted", applied=True),
        ]
    }

    observe = p4z.select_first_natural_target(
        snapshot,
        p4z.EXPERIMENT_MODES["natural-observe"],
        request_prefixes=("p4z-w0",),
    )
    action = p4z.select_first_natural_target(
        snapshot,
        p4z.EXPERIMENT_MODES["v5-action"],
        request_prefixes=("p4z-w0",),
    )

    assert observe["probe"]["decision_time"] == 2.0
    assert action["probe"]["decision_time"] == 3.0
    window = p4z.PressureWindow(expected_programs=6)
    capture = {}
    p4z.record_natural_target(window, capture, observe, snapshot, observed_mono=4.0)
    assert window.probe_observed.is_set()
    assert window.probe_decision_mono == 2.0
    assert capture["probe_observed_mono"] == 4.0


@pytest.mark.parametrize("mode_name", p4z.BASELINE_MATRIX_MODE_NAMES)
def test_matrix_workflows_do_not_wait_for_policy_probe(mode_name):
    window = p4z.PressureWindow(expected_programs=6)

    assert not window.probe_observed.is_set()
    assert p4z.pressure_probe_barrier(window, p4z.EXPERIMENT_MODES[mode_name]) is None


def test_synthetic_pressure_retains_causal_probe_barrier():
    window = p4z.PressureWindow(expected_programs=6)

    event, barrier_name = p4z.pressure_probe_barrier(window, p4z.LEGACY_MODE)

    assert event is window.probe_observed
    assert barrier_name == "pressure_probe_observed"


def test_frozen_mcp_reachability_checks_live_dependency(monkeypatch):
    class Connection:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(
        p4z.socket,
        "create_connection",
        lambda address, timeout: connection,
    )
    assert p4z.frozen_mcp_reachable()
    assert connection.closed

    def unavailable(address, timeout):
        raise ConnectionRefusedError("unavailable")

    monkeypatch.setattr(p4z.socket, "create_connection", unavailable)
    assert not p4z.frozen_mcp_reachable()


def test_continuum_pre_reset_allows_capacity_free_soft_metadata():
    snapshot = {
        "used_blocks": 0,
        "continuum_hard_retention_snapshot": {
            "active_retention_pointers": 0,
            "active_recovery_pointers": 0,
            "active_leases": 0,
            "terminal_event_reservations": 0,
            "active_soft_protections": 264,
        },
    }

    assert p4z._baseline_pre_reset_is_clean(
        snapshot,
        p4z.EXPERIMENT_MODES["continuum-v6-c768"],
    )
    assert not p4z._baseline_pre_reset_is_clean(
        snapshot,
        p4z.EXPERIMENT_MODES["fixed-observe-c768"],
    )

    snapshot["continuum_hard_retention_snapshot"]["active_leases"] = 1
    assert not p4z._baseline_pre_reset_is_clean(
        snapshot,
        p4z.EXPERIMENT_MODES["continuum-v6-c768"],
    )


def test_staged_proxy_records_probe_graph_failure():
    class FailingGraph:
        async def ainvoke(self, state, config):
            raise ConnectionError("frozen MCP unavailable")

    class UnusedGraph:
        async def ainvoke(self, state, config):
            raise AssertionError("continuation must not run")

    async def exercise():
        coordinator = p4z.WorkflowCoordinator("workflow", dict(p4z.TASK_SPECS[0]))
        token = p4z._ACTIVE_COORDINATOR.set(coordinator)
        try:
            proxy = p4z.StagedResearcherProxy(FailingGraph(), UnusedGraph())
            with pytest.raises(ConnectionError, match="frozen MCP unavailable"):
                await proxy.ainvoke(
                    {"research_topic": p4z.TASK_SPECS[0]["candidate_phrases"][0]},
                    {},
                )
        finally:
            p4z._ACTIVE_COORDINATOR.reset(token)
        return coordinator

    coordinator = asyncio.run(exercise())

    assert coordinator.branch_execution_errors == [
        {
            "program_id": next(iter(coordinator.branches)),
            "turn_index": 0,
            "expected_tool": "frozen_search",
            "exception_type": "ConnectionError",
            "message": "frozen MCP unavailable",
        }
    ]


def test_active_set_reconstruction_is_decision_time_and_mode_scoped():
    mode = p4z.EXPERIMENT_MODES["natural-observe"]
    events = [
        {
            "event_type": "acquired",
            "lease_id": "lease-a",
            "timestamp": 1.0,
            "run_id": mode.run_id,
            "phase": mode.phase,
        },
        {
            "event_type": "acquired",
            "lease_id": "lease-b",
            "timestamp": 2.0,
            "run_id": mode.run_id,
            "phase": mode.phase,
        },
        {
            "event_type": "terminal",
            "lease_id": "lease-a",
            "timestamp": 3.0,
            "run_id": mode.run_id,
            "phase": mode.phase,
        },
        {
            "event_type": "terminal",
            "lease_id": "lease-b",
            "timestamp": 5.0,
            "run_id": mode.run_id,
            "phase": mode.phase,
        },
        {
            "event_type": "acquired",
            "lease_id": "other-run",
            "timestamp": 1.0,
            "run_id": "other",
            "phase": mode.phase,
        },
    ]

    assert p4z.reconstruct_active_lease_ids(
        events, 4.0, run_id=mode.run_id, phase=mode.phase
    ) == ["lease-b"]


def test_action_conservation_closes_required_deficit():
    terminal_events = [
        {
            "lease_id": "lease-a",
            "aggregate_event_id": "release-1",
            "set_marginal_reclaimable_blocks": 8,
            "observed_free_delta": 8,
            "free_blocks_before": 20,
            "free_blocks_after": 28,
        }
    ]
    target = {
        "runtime_selected_lease_ids": ["lease-a"],
        "revoked_lease_ids": ["lease-a"],
        "action_terminal_lease_ids": ["lease-a"],
        "decision_time": 10.0,
        "action_release_reason": "admission_episode_selective_revocation",
        "action_release_operation_id": "release-1",
        "actual_outcome": "admitted",
        "prediction_consistent": True,
        "required_reclaim_blocks": 8,
        "predicted_marginal_reclaimable_blocks": 8,
        "revoked_marginal_reclaimable_blocks": 8,
        "reclaim_conservation_audit": p4z.action_reclaim_audit(
            terminal_events,
            predicted_reclaimed_blocks=8,
            probe_reclaimed_blocks=8,
            required_reclaim_blocks=8,
        ),
        "release_acknowledgements": {
            "lease-a": {
                "acknowledged": True,
                "ack_mono": 10.0,
                "source": "hard_kv_lease_terminal_event",
                "reason": "admission_episode_selective_revocation",
                "operation_id": "release-1",
            }
        },
    }

    assert p4z.action_conservation(target)
    assert not p4z.action_conservation(
        {**target, "revoked_marginal_reclaimable_blocks": 7}
    )
    assert not p4z.action_conservation(
        {**target, "action_terminal_lease_ids": ["lease-a", "lease-a"]}
    )
    early_ack = copy.deepcopy(target)
    early_ack["release_acknowledgements"]["lease-a"]["ack_mono"] = 9.99
    assert not p4z.action_conservation(early_ack)
    wrong_reason = copy.deepcopy(target)
    wrong_reason["release_acknowledgements"]["lease-a"]["reason"] = (
        "admission_flip_revocation"
    )
    assert not p4z.action_conservation(wrong_reason)
    assert not p4z.action_conservation(
        {
            **target,
            "release_acknowledgements": {
                "lease-a": {
                    "acknowledged": False,
                    "ack_mono": None,
                    "reason": None,
                }
            },
        }
    )
    assert (
        p4z.workflow_observation_end(
            [{"drain_deadline_mono": 4.0}, {"drain_deadline_mono": 7.0}]
        )
        == 7.0
    )


def test_action_conservation_audits_runtime_free_delta_difference():
    audit = p4z.action_reclaim_audit(
        [
            {
                "lease_id": "lease-a",
                "aggregate_event_id": "release-1",
                "set_marginal_reclaimable_blocks": 8,
                "observed_free_delta": 6,
                "free_blocks_before": 20,
                "free_blocks_after": 26,
            }
        ],
        predicted_reclaimed_blocks=8,
        probe_reclaimed_blocks=8,
        required_reclaim_blocks=8,
    )
    target = {
        "runtime_selected_lease_ids": ["lease-a"],
        "revoked_lease_ids": ["lease-a"],
        "action_terminal_lease_ids": ["lease-a"],
        "decision_time": 10.0,
        "action_release_reason": "admission_episode_selective_revocation",
        "action_release_operation_id": "release-1",
        "actual_outcome": "admitted",
        "prediction_consistent": True,
        "required_reclaim_blocks": 8,
        "predicted_marginal_reclaimable_blocks": 8,
        "revoked_marginal_reclaimable_blocks": 8,
        "reclaim_conservation_audit": audit,
        "release_acknowledgements": {
            "lease-a": {
                "acknowledged": True,
                "ack_mono": 10.01,
                "source": "hard_kv_lease_terminal_event",
                "reason": "admission_episode_selective_revocation",
                "operation_id": "release-1",
            }
        },
    }

    assert audit["runtime_observed_minus_attributed_blocks"] == -2
    assert audit["runtime_block_accounting_difference_reason"] == (
        p4z.RUNTIME_BLOCK_DIFFERENCE
    )
    assert p4z.action_conservation(target)
    silent = copy.deepcopy(target)
    silent["reclaim_conservation_audit"][
        "runtime_block_accounting_difference_reason"
    ] = p4z.NO_RUNTIME_BLOCK_DIFFERENCE
    assert not p4z.action_conservation(silent)

    unavailable = copy.deepcopy(target)
    unavailable["reclaim_conservation_audit"] = p4z.action_reclaim_audit(
        [
            {
                "lease_id": "lease-a",
                "aggregate_event_id": "release-1",
                "set_marginal_reclaimable_blocks": 8,
                "free_blocks_before": 20,
                "free_blocks_after": 26,
            }
        ],
        predicted_reclaimed_blocks=8,
        probe_reclaimed_blocks=8,
        required_reclaim_blocks=8,
    )
    assert (
        unavailable["reclaim_conservation_audit"][
            "runtime_block_accounting_difference_reason"
        ]
        == p4z.RUNTIME_BLOCK_DELTA_UNAVAILABLE
    )
    assert p4z.action_conservation(unavailable)


def test_progress_fallback_has_complete_actual_release_accounting():
    decision_time = 3.0
    operation_id = "fallback-operation"
    lease_id = "lease-fallback"
    target = {
        "runtime_selected_lease_ids": [],
        "revoked_lease_ids": [lease_id],
        "action_terminal_lease_ids": [lease_id],
        "action_release_reason": "admission_episode_progress_fallback",
        "action_release_operation_id": operation_id,
        "decision_time": decision_time,
        "release_acknowledgements": {
            lease_id: {
                "acknowledged": True,
                "source": "hard_kv_lease_terminal_event",
                "reason": "admission_episode_progress_fallback",
                "operation_id": operation_id,
                "ack_mono": decision_time,
            }
        },
        "reclaim_conservation_audit": {
            "schema_version": p4z.ACTION_RECLAIM_AUDIT_SCHEMA,
            "action_event_attributed_lease_ids": [lease_id],
            "action_event_operation_ids": [operation_id],
            "action_event_accounting_complete": True,
            "probe_matches_action_attribution": True,
        },
    }

    assert p4z.hard_action_accounting_complete(target)
    target["action_release_reason"] = "admission_episode_selective_revocation"
    target["release_acknowledgements"][lease_id]["reason"] = (
        "admission_episode_selective_revocation"
    )
    assert not p4z.hard_action_accounting_complete(target)


def test_action_terminal_events_match_reason_operation_and_action_boundary():
    mode = p4z.EXPERIMENT_MODES["v5-action"]
    base = {
        "event_type": "terminal",
        "lease_id": "lease-a",
        "run_id": mode.run_id,
        "phase": mode.phase,
    }
    events = [
        {
            **base,
            "timestamp": 9.0,
            "reason": "admission_episode_selective_revocation",
            "aggregate_event_id": "before-action",
        },
        {
            **base,
            "timestamp": 10.0,
            "reason": "admission_flip_revocation",
            "aggregate_event_id": "wrong-reason",
        },
        {
            **base,
            "timestamp": 10.0,
            "reason": "admission_episode_selective_revocation",
            "aggregate_event_id": "release-1",
        },
        {
            **base,
            "lease_id": "lease-b",
            "timestamp": 10.0,
            "reason": "admission_episode_selective_revocation",
            "aggregate_event_id": "release-1",
        },
    ]

    matched = p4z._corresponding_action_terminal_events(
        events,
        ["lease-a"],
        decision_time=10.0,
        release_reason="admission_episode_selective_revocation",
        run_id=mode.run_id,
        phase=mode.phase,
    )

    assert {_event["aggregate_event_id"] for _event in matched} == {"release-1"}
    assert {_event["lease_id"] for _event in matched} == {"lease-a", "lease-b"}


def test_terminal_lease_projection_collapses_physical_generation_events():
    events = [
        {"lease_id": "lease-a", "physical_slot": 3, "allocation_generation": 1},
        {"lease_id": "lease-a", "physical_slot": 4, "allocation_generation": 2},
        {"lease_id": "lease-b", "physical_slot": 5, "allocation_generation": 1},
    ]

    assert p4z._distinct_terminal_lease_ids(events) == ["lease-a", "lease-b"]


def test_workflow_record_uses_graph_terminal_and_failure_deadline():
    completed = {
        "outcome": "completed",
        "workflow_submit_mono": 1.0,
        "workflow_terminal_mono": 5.0,
        "execution_terminal_mono": 5.0,
        "cleanup_terminal_mono": 8.0,
        "drain_deadline_mono": 90.0,
        "frozen_drain_deadline_mono": 90.0,
        "final_report": "complete",
        "valid": False,
    }
    p4z.finalize_workflow_record(
        completed,
        [{"failure": False, "truncated": False, "prompt_tokens_local": 20}],
    )
    assert completed["workflow_terminal_mono"] == 5.0
    assert completed["drain_deadline_mono"] == 5.0
    assert completed["valid"] is True
    assert completed["effective_prompt_tokens"] == 20
    assert completed["truncated_request_count"] == 0
    assert completed["intermediate_truncated_request_nodes"] == []
    assert p4z.workflow_primary_elapsed_s(completed) == 4.0

    failed = {
        **completed,
        "outcome": "completed",
        "workflow_terminal_mono": 5.0,
        "frozen_drain_deadline_mono": 90.0,
    }
    p4z.finalize_workflow_record(
        failed,
        [{"failure": True, "truncated": False, "prompt_tokens_local": 20}],
    )
    assert failed["outcome"] == "failed"
    assert failed["workflow_terminal_mono"] is None
    assert failed["drain_deadline_mono"] == 90.0
    assert failed["valid"] is False

    deadline_missed = {
        **completed,
        "outcome": "completed",
        "workflow_terminal_mono": 91.0,
        "execution_terminal_mono": 91.0,
        "frozen_drain_deadline_mono": 90.0,
    }
    p4z.finalize_workflow_record(deadline_missed, [])
    assert deadline_missed["outcome"] == "timed_out"
    assert deadline_missed["workflow_terminal_mono"] is None
    assert deadline_missed["drain_deadline_mono"] == 90.0


def test_workflow_record_keeps_intermediate_length_as_diagnostic_only():
    def record() -> dict[str, object]:
        return {
            "outcome": "completed",
            "workflow_submit_mono": 1.0,
            "workflow_terminal_mono": 5.0,
            "execution_terminal_mono": 5.0,
            "drain_deadline_mono": 90.0,
            "frozen_drain_deadline_mono": 90.0,
            "final_report": "complete report",
            "valid": False,
        }

    intermediate = record()
    p4z.finalize_workflow_record(
        intermediate,
        [
            {
                "node": "compress_research",
                "finish_reason": "length",
                "truncated": True,
                "failure": False,
                "prompt_tokens_local": 20,
            },
            {
                "node": "final_report_generation",
                "finish_reason": "stop",
                "truncated": False,
                "failure": False,
                "prompt_tokens_local": 30,
            },
        ],
    )
    assert intermediate["outcome"] == "completed"
    assert intermediate["valid"] is True
    assert intermediate["workflow_terminal_mono"] == 5.0
    assert intermediate["drain_deadline_mono"] == 5.0
    assert intermediate["truncated_request_count"] == 1
    assert intermediate["truncated_request_nodes"] == ["compress_research"]
    assert intermediate["intermediate_truncated_request_count"] == 1
    assert intermediate["intermediate_truncated_request_nodes"] == [
        "compress_research"
    ]
    assert intermediate["terminal_truncated_request_count"] == 0

    final_truncated = record()
    p4z.finalize_workflow_record(
        final_truncated,
        [
            {
                "node": "final_report_generation",
                "finish_reason": "length",
                "truncated": True,
                "failure": False,
                "prompt_tokens_local": 30,
            }
        ],
    )
    assert final_truncated["outcome"] == "truncated"
    assert final_truncated["valid"] is False
    assert final_truncated["workflow_terminal_mono"] is None
    assert final_truncated["terminal_truncated_request_count"] == 1

    failed = record()
    p4z.finalize_workflow_record(
        failed,
        [
            {
                "node": "compress_research",
                "finish_reason": "length",
                "truncated": True,
                "failure": False,
                "prompt_tokens_local": 20,
            },
            {
                "node": "final_report_generation",
                "finish_reason": None,
                "truncated": False,
                "failure": True,
                "prompt_tokens_local": 30,
            },
        ],
    )
    assert failed["outcome"] == "failed"
    assert failed["valid"] is False
    assert failed["workflow_terminal_mono"] is None


def test_repeat_identity_keeps_pairing_keys_and_unique_sessions(tmp_path):
    mode = p4z.EXPERIMENT_MODES["v5-action"]
    first = p4z.new_session_identity(mode, "pair-03")
    second = p4z.new_session_identity(mode, "pair-03")

    assert first["arm_key"] == second["arm_key"] == "v5-action"
    assert first["repeat_block_id"] == second["repeat_block_id"] == "pair-03"
    assert first["session_id"] != second["session_id"]
    assert p4z.experiment_run_dir(tmp_path, mode, "pair-03") == (
        tmp_path / f"{mode.run_id}__pair-03"
    )
    with pytest.raises(ValueError, match="repeat_block_id"):
        p4z.new_session_identity(mode, "../pair-03")


def test_target_request_id_mapping_is_unique():
    rows = [
        {
            "request_id": "p4z-w0-0001",
            "scheduler_request_id": "chatcmpl-p4z-w0-0001-suffix",
        },
        {"request_id": "p4z-w1-0001"},
    ]

    assert (
        p4z.resolve_target_request_id("chatcmpl-p4z-w0-0001-suffix", rows)
        == "p4z-w0-0001"
    )
    with pytest.raises(ValueError, match="maps to 0"):
        p4z.resolve_target_request_id("chatcmpl-missing", rows)
    with pytest.raises(ValueError, match="maps to 2"):
        p4z.resolve_target_request_id(
            "chatcmpl-p4z-w0-0001-suffix",
            [
                {"request_id": "p4z-w0-0001"},
                {"request_id": "p4z-w0-0001-suffix"},
            ],
        )


def test_prepare_reports_consumed_and_produced_wait_classes(monkeypatch):
    monkeypatch.setattr(
        p4z,
        "build_topk_kv_params",
        lambda **_kwargs: {"offload_trace_id": "test-trace"},
    )

    async def exercise():
        coordinator = p4z.WorkflowCoordinator("wf", dict(p4z.TASK_SPECS[0]))
        tracker = p4z.TopKLeaseTracker(
            object(),
            Path("trace.jsonl"),
            "wf",
            coordinator,
            p4z.PressureWindow(expected_programs=6),
            request_prefix="test",
        )
        tracker.program_turns["wf:supervisor"] = 2
        tracker.pending_dependencies[("wf:supervisor", 2)] = {
            "dependency_wait_class": p4z.FANOUT_JOIN_PENDING
        }

        async def prompt_tokens(*_args):
            return 128

        tracker._prompt_tokens = prompt_tokens
        return await tracker.prepare(
            SimpleNamespace(max_tokens=64),
            [],
            None,
            SimpleNamespace(metadata={"langgraph_node": "supervisor"}),
            {},
        )

    call = asyncio.run(exercise())

    assert call["wait_class"] == p4z.FANOUT_JOIN_PENDING
    assert call["consumed_dependency_wait_class"] == p4z.FANOUT_JOIN_PENDING
    assert call["produced_dependency_wait_class"] == p4z.IMMEDIATE_CHILD_PENDING


def test_turn2_source_lease_is_locally_tracked_until_cleanup():
    class FakeControl:
        def __init__(self):
            self.calls = []

        async def post(self, path, payload=None):
            self.calls.append((path, payload))
            return {"status": "released"}

    async def exercise():
        control = FakeControl()
        coordinator = p4z.WorkflowCoordinator("wf", dict(p4z.TASK_SPECS[0]))
        tracker = p4z.TopKLeaseTracker(
            control,
            Path("trace.jsonl"),
            "wf",
            coordinator,
            p4z.PressureWindow(expected_programs=6),
            request_prefix="test",
        )
        call = {
            "node": "researcher",
            "program_id": "wf:branch",
            "turn_index": 2,
            "continuing": True,
            "critical_path_weight": 4.0,
            "prefix_benefit_ms": 8.0,
            "dependency_wait_class": p4z.IMMEDIATE_CHILD_PENDING,
            "dependency_wait_deadline_mono": None,
            "submit_mono": 1.0,
        }
        result = SimpleNamespace(
            generations=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[{"name": "frozen_fetch"}],
                        usage_metadata={"input_tokens": 10, "output_tokens": 1},
                    ),
                    generation_info={"finish_reason": "tool_calls"},
                )
            ],
            llm_output={},
        )

        await tracker.finish(call, result)
        assert ("wf:branch", 3) in tracker.pending_dependencies
        assert control.calls == []
        await tracker.cleanup(cause="error", source="test")
        return tracker, control

    tracker, control = asyncio.run(exercise())

    assert tracker.pending_dependencies == {}
    assert len(control.calls) == 1
    assert control.calls[0][1]["state"] == "terminal_confirmed"


@pytest.mark.parametrize(
    ("mode_name", "hard_enabled", "v6_enabled", "arrival_claim"),
    [
        ("accl-v5-action-c768", True, False, False),
        ("accl-v5-adaptive-headroom-c768", True, False, False),
        (p4z.BOUNDED_REPAIR_MODE, True, False, False),
        (p4z.RANKED_FALLBACK_MODE, True, False, False),
        ("fixed-observe-c768", True, False, False),
        ("continuum-v6-c768", False, True, True),
    ],
)
def test_three_arm_retention_params_are_exact(
    mode_name, hard_enabled, v6_enabled, arrival_claim
):
    mode = p4z.EXPERIMENT_MODES[mode_name]
    params = p4z.build_topk_kv_params(
        program_id="workflow:researcher",
        program_order=2,
        turn_index=1,
        continuing=True,
        node="researcher",
        ttl_ms=p4z.RESEARCHER_TTL_MS,
        prompt_tokens=128,
        trace_file="trace.jsonl",
        critical_weight=9.0,
        initial_latched=True,
        online_signal={"critical_probability_proxy": 0.5},
        dependency_wait_class=p4z.IMMEDIATE_CHILD_PENDING,
        run_id=mode.run_id,
        phase=mode.phase,
        policy=mode.policy,
        action_fence_attempts=mode.action_fence_attempts,
        retention_contract=mode.retention_contract,
        program_priority_enabled=True,
        adaptive_headroom_max_extra_leases=(mode.adaptive_headroom_max_extra_leases),
        adaptive_headroom_max_extra_blocks=(mode.adaptive_headroom_max_extra_blocks),
        adaptive_headroom_off_critical_non_confirmed_only=(
            mode.adaptive_headroom_off_critical_non_confirmed_only
        ),
        hard_admission_overlimit_policy=(mode.hard_admission_overlimit_policy),
    )

    assert params["continuum_retention_contract"] == mode.retention_contract
    assert params["continuum_program_priority_enabled"] is True
    assert params["continuum_hard_lease_enabled"] is hard_enabled
    assert params["continuum_hard_admission_enabled"] is hard_enabled
    assert params["continuum_v6_mode_enabled"] is v6_enabled
    assert params["continuum_arrival_claim_enabled"] is arrival_claim
    assert params["continuum_hard_admission_adaptive_headroom_max_extra_leases"] == (
        1
        if mode_name
        in {
            "accl-v5-adaptive-headroom-c768",
            p4z.BOUNDED_REPAIR_MODE,
            p4z.RANKED_FALLBACK_MODE,
        }
        else 0
    )
    assert params["continuum_hard_admission_adaptive_headroom_max_extra_blocks"] == (
        128
        if mode_name
        in {
            "accl-v5-adaptive-headroom-c768",
            p4z.BOUNDED_REPAIR_MODE,
            p4z.RANKED_FALLBACK_MODE,
        }
        else 0
    )
    assert params[
        "continuum_hard_admission_adaptive_headroom_"
        "off_critical_non_confirmed_only"
    ] == (mode_name == p4z.BOUNDED_REPAIR_MODE)
    assert params["continuum_hard_admission_overlimit_policy"] == (
        p4z.HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
        if mode_name == p4z.RANKED_FALLBACK_MODE
        else p4z.HARD_ADMISSION_OVERLIMIT_RELEASE_ALL
    )
    if v6_enabled:
        assert params["continuum_arrival_claim_max_ms"] == 600_000.0
        assert params["kv_policy_scope"] == "ttl_only"
        assert params["kv_segments"][0]["ttl_state"] == "ttl_protected"
        assert params["kv_policy_intents"][0]["action"] == "keep_gpu_protected"
        assert params["continuum_hard_lease_dependency_wait_class"] is None
        assert params["continuum_ttl_decision"]["online_signal"] is None
    else:
        assert params["continuum_hard_lease_arrival_max_ms"] == 5_000.0
        assert (
            params["continuum_hard_lease_dependency_wait_class"]
            == p4z.IMMEDIATE_CHILD_PENDING
        )


def test_leases_off_params_preserve_telemetry_and_disable_retention():
    mode = p4z.ExperimentMode(
        name="leases-off-vllm-equivalent",
        run_id="p4ae-test-leases-off",
        phase="p4ae-test-leases-off",
        policy="observe_only",
        action_fence_attempts=p4z.ACTION_FENCE_ATTEMPTS,
        retention_contract=p4z.NO_LEASE_VLLM_EQUIVALENT,
        criticality_source="none",
    )

    params = p4z.build_topk_kv_params(
        program_id="workflow:researcher",
        program_order=3,
        turn_index=2,
        continuing=True,
        node="researcher",
        ttl_ms=p4z.RESEARCHER_TTL_MS,
        prompt_tokens=128,
        trace_file="trace.jsonl",
        critical_weight=99.0,
        initial_latched=True,
        online_signal={"critical_probability_proxy": 0.9},
        run_id=mode.run_id,
        phase=mode.phase,
        policy=mode.policy,
        action_fence_attempts=mode.action_fence_attempts,
        retention_contract=mode.retention_contract,
        program_priority_enabled=True,
    )

    assert params["continuum_adapter"] == "current_vllm_v1"
    assert params["continuum_retention_contract"] == p4z.NO_LEASE_VLLM_EQUIVALENT
    assert params["continuum_program_order"] == 0
    assert params["continuum_ttl_ms"] == 0.0
    assert params["continuum_program_priority_enabled"] is False
    assert params["continuum_arrival_claim_enabled"] is False
    assert params["continuum_v6_mode_enabled"] is False
    assert params["continuum_hard_lease_enabled"] is False
    assert params["continuum_hard_admission_enabled"] is False
    assert params["kv_policy_scope"] == "ttl_only"
    assert params["kv_policy_intents"] == []
    assert all(
        segment["ttl_state"] == "ttl_invalid"
        and segment["ttl_duration"] == 0.0
        for segment in params["kv_segments"]
    )


def test_static_dag_signal_is_uniform_and_ignores_runtime_search(monkeypatch):
    captured = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        return {"offload_trace_id": "static-dag-test"}

    monkeypatch.setattr(p4z, "build_topk_kv_params", fake_build)

    async def exercise():
        task_spec = dict(p4z.TASK_SPECS[0])
        coordinator = p4z.WorkflowCoordinator(
            "wf",
            task_spec,
            expected_branches=4,
            top_k=1,
            start_mono=10.0,
        )
        topic = str(task_spec["candidate_phrases"][0])
        program_id = await coordinator.register(topic)
        mode = p4z.ExperimentMode(
            name="accl-v5-static-dag-c768",
            run_id="p4ae-test-static-dag",
            phase="p4ae-test-static-dag",
            policy="selective_episode_v5_adaptive_headroom",
            action_fence_attempts=1,
            retention_contract=p4z.ACCL_HARD_V5,
            adaptive_headroom_max_extra_leases=1,
            adaptive_headroom_max_extra_blocks=128,
            criticality_source="static_dag",
        )
        tracker = p4z.TopKLeaseTracker(
            object(),
            Path("trace.jsonl"),
            "wf",
            coordinator,
            p4z.PressureWindow(expected_programs=4),
            request_prefix="test",
            mode=mode,
        )
        tracker.program_turns[program_id] = 2

        async def prompt_tokens(*_args):
            return 128

        tracker._prompt_tokens = prompt_tokens
        call = await tracker.prepare(
            SimpleNamespace(max_tokens=64),
            [SimpleNamespace(type="human", content=topic)],
            None,
            SimpleNamespace(metadata={"langgraph_node": "researcher"}),
            {},
        )
        return coordinator, call

    coordinator, call = asyncio.run(exercise())

    assert coordinator.online_signals == {}
    assert call["online_signal"]["source"] == "static_dag_frontier_uniform"
    assert call["online_signal"]["critical_probability_proxy"] == 0.25
    assert call["online_signal"]["search_top_score"] is None
    assert call["online_signal"]["search_margin"] is None
    assert call["critical_path_weight"] == pytest.approx(
        0.25 * call["prefix_benefit_ms"]
    )
    assert captured["policy"] == "selective_episode_v5_adaptive_headroom"
    assert captured["adaptive_headroom_max_extra_leases"] == 1
    assert captured["adaptive_headroom_max_extra_blocks"] == 128


def test_continuum_soft_state_lifecycle_never_posts_hard_state():
    class RejectingControl:
        def __init__(self):
            self.calls = []

        async def post(self, path, payload=None):
            self.calls.append((path, payload))
            raise AssertionError("soft v6 must not post continuation state")

    async def exercise():
        control = RejectingControl()
        coordinator = p4z.WorkflowCoordinator("wf", dict(p4z.TASK_SPECS[0]))
        tracker = p4z.TopKLeaseTracker(
            control,
            Path("trace.jsonl"),
            "wf",
            coordinator,
            p4z.PressureWindow(expected_programs=6),
            request_prefix="test",
            mode=p4z.EXPERIMENT_MODES["continuum-v6-c768"],
        )
        event = await tracker._state_update(
            program_id="wf:supervisor",
            expected_child_turn_index=1,
            state="confirmed_pending",
            critical_path_weight=0.0,
            source="test",
            cause="adjacent_child_pending",
            dependency_wait_class=p4z.IMMEDIATE_CHILD_PENDING,
        )
        await tracker.cleanup(cause="terminal", source="test")
        return control, tracker, event

    control, tracker, event = asyncio.run(exercise())

    assert control.calls == []
    assert event["control_posted"] is False
    assert event["result"]["status"] == "tracked_locally"
    assert tracker.pending_dependencies == {}


def test_baseline_matrix_has_all_balanced_cells_and_strict_identity(monkeypatch):
    monkeypatch.setattr(p4z, "_baseline_source_hashes", lambda: {"runner": "sha"})
    cells = p4z.baseline_matrix_cells()
    manifest = p4z.baseline_matrix_manifest()
    order_id = ">".join(p4z.BASELINE_MATRIX_ORDERS["B1"])
    mode = p4z.EXPERIMENT_MODES["continuum-v6-c768"]

    assert len(cells) == 18
    assert manifest["source_hashes"] == {"runner": "sha"}
    assert manifest["bootstrap_draws"] == 10_000
    assert manifest["bootstrap_seed"] == 20_260_806
    assert manifest["victim_accounting"] == p4z.BASELINE_VICTIM_ACCOUNTING
    for mode_name in p4z.BASELINE_MATRIX_MODE_NAMES:
        positions = [
            cell["arm_position"] for cell in cells if cell["mode"] == mode_name
        ]
        assert positions.count(1) == positions.count(2) == positions.count(3) == 2
    identity = p4z.new_session_identity(
        mode,
        "B1",
        matrix_id=p4z.BASELINE_MATRIX_ID,
        arm_position=3,
        order_id=order_id,
    )
    assert identity["arm_key"] == "continuum_v6_c768"
    assert identity["matrix_id"] == p4z.BASELINE_MATRIX_ID
    with pytest.raises(ValueError, match="matrix cell"):
        p4z.new_session_identity(
            mode,
            "B1",
            matrix_id=p4z.BASELINE_MATRIX_ID,
            arm_position=2,
            order_id=order_id,
        )


def test_development_block_manifest_is_bounded_and_preserves_v4(monkeypatch):
    monkeypatch.setattr(p4z, "_baseline_source_hashes", lambda: {"runner": "sha"})

    manifest = p4z.development_block_manifest()
    cells = manifest["cells"]

    assert manifest["schema_version"] == p4z.DEVELOPMENT_BLOCK_SCHEMA
    assert manifest["matrix_id"] == p4z.DEVELOPMENT_BLOCK_MATRIX_ID
    assert manifest["study_role"] == "bounded_development"
    assert manifest["claim_boundary"] == "development_only_no_paper_system_claim"
    assert manifest["planned_repeat_count"] == 1
    assert manifest["workflow_count_per_cell"] == len(p4z.TASK_SPECS) == 2
    assert manifest["fresh_server_per_cell"] is True
    assert "bootstrap_draws" not in manifest
    assert "bootstrap_seed" not in manifest
    assert cells == p4z.development_block_cells()
    assert [cell["repeat_block_id"] for cell in cells] == ["D1", "D1"]
    assert [cell["mode"] for cell in cells] == [
        "accl-v5-action-c768",
        "continuum-v6-c768",
    ]
    assert [cell["arm_position"] for cell in cells] == [1, 2]
    assert manifest["server_launch_contract"] == p4z.BASELINE_SERVER_LAUNCH_CONTRACT
    assert manifest["arrival_trace_sha256"] == p4z.BASELINE_ARRIVAL_TRACE_SHA256
    assert manifest["slo_calibration_sha256"] == p4z.BASELINE_SLO_ARTIFACT_SHA256
    assert manifest["failure_rule"] == p4z.BASELINE_FAILURE_RULE
    assert manifest["victim_accounting"] == p4z.BASELINE_VICTIM_ACCOUNTING
    assert manifest["source_hashes"] == {"runner": "sha"}

    config = p4z._experiment_config(
        "http://127.0.0.1:8100",
        p4z.EXPERIMENT_MODES["accl-v5-action-c768"],
        repeat_block_id="D1",
        matrix_id=p4z.DEVELOPMENT_BLOCK_MATRIX_ID,
        arm_position=1,
        order_id=">".join(p4z.DEVELOPMENT_BLOCK_ORDER),
    )
    assert config["study_role"] == "bounded_development"
    assert config["workflow_count_per_cell"] == 2
    assert config["fresh_server_per_cell"] is True
    assert "bootstrap_draws" not in config
    assert "bootstrap_seed" not in config

    baseline = p4z.baseline_matrix_manifest()
    assert baseline["schema_version"] == p4z.BASELINE_MATRIX_SCHEMA
    assert len(baseline["cells"]) == 18
    assert baseline["bootstrap_draws"] == p4z.BASELINE_BOOTSTRAP_DRAWS
    assert baseline["bootstrap_seed"] == p4z.BASELINE_BOOTSTRAP_SEED


def test_adaptive_headroom_manifest_adds_one_bounded_treatment(monkeypatch):
    monkeypatch.setattr(p4z, "_baseline_source_hashes", lambda: {"runner": "sha"})

    manifest = p4z.development_block_manifest(
        p4z.DEVELOPMENT_ADAPTIVE_HEADROOM_MATRIX_ID
    )

    assert manifest["matrix_id"] == p4z.DEVELOPMENT_ADAPTIVE_HEADROOM_MATRIX_ID
    assert manifest["repeat_block_id"] == "D2"
    assert manifest["order_id"] == ">".join(p4z.DEVELOPMENT_ADAPTIVE_HEADROOM_ORDER)
    assert [cell["mode"] for cell in manifest["cells"]] == [
        "accl-v5-action-c768",
        "accl-v5-adaptive-headroom-c768",
        "continuum-v6-c768",
    ]
    assert [cell["arm_position"] for cell in manifest["cells"]] == [1, 2, 3]
    assert manifest["planned_repeat_count"] == 1
    assert manifest["workflow_count_per_cell"] == 2
    assert manifest["claim_boundary"] == ("development_only_no_paper_system_claim")
    assert manifest["selector_score_frozen"] is True
    assert manifest["computed_token_success_direction"] is None
    assert manifest["adaptive_headroom_budget"] == {
        "max_extra_leases_per_action": 1,
        "max_extra_reclaimable_blocks_per_action": 128,
        "arrived_extra_leases_allowed": False,
        "confirmed_pending_extra_leases_allowed": True,
    }


def test_development_block_checks_join_manifest_cells_uniquely(tmp_path, monkeypatch):
    monkeypatch.setattr(p4z, "_baseline_source_hashes", lambda: {"runner": "sha"})
    manifest_path = tmp_path / "development-manifest.json"
    manifest = p4z.development_block_manifest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    order_id = ">".join(p4z.DEVELOPMENT_BLOCK_ORDER)
    mode = p4z.EXPERIMENT_MODES["continuum-v6-c768"]

    checks = p4z._development_block_checks(
        manifest_path,
        mode,
        matrix_id=p4z.DEVELOPMENT_BLOCK_MATRIX_ID,
        repeat_block_id="D1",
        arm_position=2,
        order_id=order_id,
    )

    assert all(checks.values())
    assert "matrix_bootstrap_contract_exact" not in checks

    duplicate = copy.deepcopy(manifest)
    duplicate["cells"].append(copy.deepcopy(duplicate["cells"][1]))
    manifest_path.write_text(json.dumps(duplicate), encoding="utf-8")
    duplicate_checks = p4z._development_block_checks(
        manifest_path,
        mode,
        matrix_id=p4z.DEVELOPMENT_BLOCK_MATRIX_ID,
        repeat_block_id="D1",
        arm_position=2,
        order_id=order_id,
    )

    assert duplicate_checks["matrix_cells_exact"] is False
    assert duplicate_checks["matrix_selected_cell_exact"] is False


def test_continuum_v6_actions_preserve_exact_victim_generations():
    action = {
        "action_id": "continuum-v6-pressure-action:1",
        "action": "release_soft_ttl_owner",
        "reason": "continuum_v6_deadlock_victim",
        "decision_time": 10.0,
        "target_request_id": "target-1",
        "target_program_id": "program-target",
        "required_free_blocks": 8,
        "available_blocks_before": 2,
        "available_blocks_after": 8,
        "released_owner_request_id": "owner-1",
        "released_owner_program_id": "program-owner",
        "released_protection_count": 2,
        "capacity_gain_blocks": 6,
        "victims": [
            {
                "physical_slot": 11,
                "allocation_generation": 2,
                "logical_block_id": 3,
            },
            {
                "physical_slot": 12,
                "allocation_generation": 4,
                "logical_block_id": 4,
            },
        ],
    }
    snapshot = {
        "continuum_v6_pressure_actions": [action],
        "continuum_v6_snapshot": {
            "continuum_v6_pressure_actions_dropped": 0,
            "continuum_v6_pressure_actions_drained": 1,
            "continuum_v6_pressure_victims": 1,
            "continuum_v6_pressure_released_protections": 2,
            "continuum_v6_pressure_capacity_blocks": 6,
            "continuum_v6_pressure_actions_buffered": 0,
        },
    }

    rows = p4z.continuum_v6_action_rows(snapshot)
    evidence = p4z.continuum_v6_action_evidence(snapshot)

    assert evidence["passed"]
    assert len(rows) == 2
    assert {
        (row["physical_slot"], row["allocation_generation"], row["logical_block_id"])
        for row in rows
    } == {(11, 2, 3), (12, 4, 4)}
    assert {row["target_request_id"] for row in rows} == {"target-1"}
    assert {row["released_owner_request_id"] for row in rows} == {"owner-1"}
    accounting = p4z.baseline_victim_accounting(
        rows, p4z.EXPERIMENT_MODES["continuum-v6-c768"]
    )
    assert accounting["passed"]
    assert accounting["action_count"] == 1
    assert accounting["actual_victim_count"] == 1
    assert accounting["physical_generation_victim_count"] == 2
    assert accounting["physical_protection_generation_edge_count"] == 2
    assert accounting["actual_reclaimed_blocks"] == 6


def _continuum_v6_action_fixture(
    action_index, owner_request_id, victims, capacity_gain_blocks
):
    available_blocks_before = 10
    return {
        "action_id": f"continuum-v6-pressure-action:{action_index}",
        "action": "release_soft_ttl_owner",
        "reason": "continuum_v6_deadlock_victim",
        "decision_time": 10.0 + action_index,
        "target_request_id": f"target-{action_index}",
        "target_program_id": f"program-target-{action_index}",
        "required_free_blocks": 20,
        "available_blocks_before": available_blocks_before,
        "available_blocks_after": available_blocks_before + capacity_gain_blocks,
        "released_owner_request_id": owner_request_id,
        "released_owner_program_id": f"program-{owner_request_id}",
        "released_protection_count": len(victims),
        "capacity_gain_blocks": capacity_gain_blocks,
        "victims": victims,
    }


def _continuum_v6_snapshot_fixture(actions):
    return {
        "continuum_v6_pressure_actions": actions,
        "continuum_v6_snapshot": {
            "continuum_v6_pressure_actions_dropped": 0,
            "continuum_v6_pressure_actions_drained": len(actions),
            "continuum_v6_pressure_victims": len(actions),
            "continuum_v6_pressure_released_protections": sum(
                action["released_protection_count"] for action in actions
            ),
            "continuum_v6_pressure_capacity_blocks": sum(
                action["capacity_gain_blocks"] for action in actions
            ),
            "continuum_v6_pressure_actions_buffered": 0,
        },
    }


def test_continuum_v6_allows_shared_physical_generation_across_owners():
    shared_generation = {
        "physical_slot": 11,
        "allocation_generation": 2,
        "logical_block_id": 3,
    }
    actions = [
        _continuum_v6_action_fixture(1, "owner-1", [shared_generation], 4),
        _continuum_v6_action_fixture(2, "owner-2", [shared_generation], 5),
    ]
    snapshot = _continuum_v6_snapshot_fixture(actions)

    evidence = p4z.continuum_v6_action_evidence(snapshot)
    rows = p4z.continuum_v6_action_rows(snapshot)
    accounting = p4z.baseline_victim_accounting(
        rows, p4z.EXPERIMENT_MODES["continuum-v6-c768"]
    )

    assert evidence["passed"]
    assert evidence["checks"]["victim_generations_unique"]
    assert accounting["passed"]
    assert accounting["checks"]["physical_generations_unique"]
    assert accounting["actual_victim_count"] == 2
    assert accounting["physical_generation_victim_count"] == 1
    assert accounting["physical_protection_generation_edge_count"] == 2
    assert accounting["physical_generation_victims"] == [shared_generation]
    assert accounting["actual_reclaimed_blocks"] == 9


def test_continuum_v6_rejects_duplicate_physical_generation_within_action():
    duplicated_generation = {
        "physical_slot": 11,
        "allocation_generation": 2,
        "logical_block_id": 3,
    }
    actions = [
        _continuum_v6_action_fixture(
            1,
            "owner-1",
            [duplicated_generation, dict(duplicated_generation)],
            4,
        )
    ]
    snapshot = _continuum_v6_snapshot_fixture(actions)

    evidence = p4z.continuum_v6_action_evidence(snapshot)
    rows = p4z.continuum_v6_action_rows(snapshot)
    accounting = p4z.baseline_victim_accounting(
        rows, p4z.EXPERIMENT_MODES["continuum-v6-c768"]
    )

    assert not evidence["passed"]
    assert not evidence["checks"]["victim_generations_unique"]
    assert not accounting["passed"]
    assert not accounting["checks"]["physical_generations_unique"]
    assert accounting["physical_generation_victim_count"] == 1
    assert accounting["physical_protection_generation_edge_count"] == 2


def test_accl_shared_physical_generation_edges_are_nonblocking_diagnostics():
    shared_generation = {
        "physical_slot": 11,
        "allocation_generation": 2,
    }
    rows = []
    for index in (1, 2):
        lease_id = f"lease-{index}"
        rows.append(
            {
                "action_id": f"action-{index}",
                "owner_victim_generation_ids": [lease_id],
                "applied_revoked_lease_ids": [lease_id],
                "owner_victim_generation_count": 1,
                "physical_generation_victim_count": 1,
                "physical_generation_victims": [dict(shared_generation)],
                "action_attributed_reclaimed_blocks": 1,
                "source_selected_lease_ids_unique": True,
                "source_revoked_lease_ids_unique": True,
                "action_accounting_complete": True,
            }
        )

    accounting = p4z.baseline_victim_accounting(
        rows, p4z.EXPERIMENT_MODES["accl-v5-action-c768"]
    )

    assert accounting["passed"]
    assert not accounting["checks"]["physical_generations_unique"]
    assert "physical_generations_unique" not in accounting["validity_check_names"]
    assert accounting["nonblocking_diagnostics"][
        "physical_generation_edge_overlap_count"
    ] == 1
    assert accounting["actual_victim_generation_ids"] == ["lease-1", "lease-2"]


def _hard_action_fixture(action_index):
    mode = p4z.EXPERIMENT_MODES["accl-v5-action-c768"]
    lease_id = f"lease-{action_index}"
    runtime_request_id = f"runtime-{action_index}"
    action_id = f"action-{action_index}"
    operation_id = f"operation-{action_index}"
    decision_time = 10.0 + action_index
    observation = {
        "actual_outcome": "kv_blocked",
        "prediction_consistent": False,
        "probe": {
            "attempt_id": action_id,
            "request_id": runtime_request_id,
            "decision_time": decision_time,
            "episode_blocked_ms": 4.0,
            "revocation_applied": True,
            "revocation_policy": "selective_episode_v5",
            "progress_fallback_applied": False,
            "required_reclaim_blocks": 1,
            "revoked_marginal_reclaimable_blocks": 2,
            "lease_ids": [lease_id],
            "selected_subset_lease_ids": [lease_id],
            "revoked_lease_ids": [lease_id],
            "subset_counterfactuals": [
                {
                    "lease_ids": [lease_id],
                    "counterfactual": {"marginal_reclaimable_blocks": 2},
                }
            ],
        },
    }
    events = [
        {
            "event_type": "acquired",
            "lease_id": lease_id,
            "run_id": mode.run_id,
            "phase": mode.phase,
            "workflow_id": f"program-{action_index}",
            "source_turn_index": 2,
            "expected_child_turn_index": 3,
            "timestamp": decision_time - 1.0,
        }
    ]
    for offset in range(2):
        events.append(
            {
                "event_type": "terminal",
                "lease_id": lease_id,
                "run_id": mode.run_id,
                "phase": mode.phase,
                "reason": "admission_episode_selective_revocation",
                "timestamp": decision_time,
                "operation_id": operation_id,
                "aggregate_event_id": operation_id,
                "set_marginal_reclaimable_blocks": 2,
                "observed_free_delta": 2,
                "free_blocks_before": 0,
                "free_blocks_after": 2,
                "physical_slot": action_index * 10 + offset,
                "allocation_generation": action_index,
            }
        )
    request = {
        "request_id": f"logical-{action_index}",
        "scheduler_request_id": runtime_request_id,
        "failure": False,
        "submit_mono": 1.0,
        "retention_contract": mode.retention_contract,
        "scheduler_add_request_mono": 1.0,
        "queue_wait_ms": 1.0,
        "kv_blocked_before_admission": True,
        "cached_prompt_tokens": 0,
        "computed_prompt_tokens": 1,
    }
    return observation, events, request


def _baseline_workflow_rows():
    return [
        {
            "workflow_id": f"workflow-{index}",
            "workflow_submit_mono": float(index),
            "frozen_drain_deadline_mono": float(index + 10),
            "drain_deadline_mono": float(index + 2),
            "workflow_terminal_mono": float(index + 2),
            "outcome": "completed",
            "valid": True,
            "final_report": "complete",
        }
        for index in range(len(p4z.TASK_SPECS))
    ]


def _baseline_coordinator_rows(protocol_errors=()):
    return [
        {
            "workflow_id": f"workflow-{index}",
            "protocol_errors": list(protocol_errors) if index == 0 else [],
            "branch_execution_errors": [],
            "decision_mono": float(index + 1),
            "selected_program_ids": [f"workflow-{index}:branch:0"],
            "ranking": [
                {"program_id": f"workflow-{index}:branch:{rank}"}
                for rank in range(p4z.BRANCHES_PER_WORKFLOW)
            ],
            "branches": [
                {
                    "program_id": f"workflow-{index}:branch:{rank}",
                    "planner_rank": rank,
                    "tool_sequence": [
                        "frozen_search",
                        "think_tool",
                        "frozen_fetch",
                    ],
                }
                for rank in range(p4z.BRANCHES_PER_WORKFLOW)
            ],
        }
        for index in range(len(p4z.TASK_SPECS))
    ]


def test_full_hard_action_rows_and_baseline_conservation(monkeypatch):
    mode = p4z.EXPERIMENT_MODES["accl-v5-action-c768"]
    fixtures = [_hard_action_fixture(index) for index in (1, 2)]
    observations = [fixture[0] for fixture in fixtures]
    observations[0]["probe"].update(
        {
            "overlimit_policy": "v5_ranked_prefix",
            "ranked_fallback_applied": True,
            "ranked_fallback_order": ["lease-1", "lease-spared"],
            "ranked_fallback_evaluations": 3,
            "release_overshoot_blocks": 1,
        }
    )
    events = [event for fixture in fixtures for event in fixture[1]]
    requests = [fixture[2] for fixture in fixtures]
    snapshot = {
        "continuum_hard_admission_observations": observations,
        "continuum_hard_lease_events": events,
        "continuum_hard_admission_snapshot": {
            "counters": {
                "hard_continuation_state_missing": 0,
                "hard_admission_action_events": 2,
                "hard_admission_action_leases": 2,
                "hard_admission_action_reclaimed_blocks": 4,
            }
        },
        "continuum_hard_scientific_status": {
            "valid": True,
            "first_failure": None,
            "policy_failure_count": 0,
        },
    }
    rows = p4z.hard_admission_action_rows(snapshot, mode, requests)

    assert [row["action_id"] for row in rows] == ["action-1", "action-2"]
    assert {
        lease_id for row in rows for lease_id in row["applied_revoked_lease_ids"]
    } == {"lease-1", "lease-2"}
    assert sum(row["action_attributed_reclaimed_blocks"] for row in rows) == 4
    assert sum(row["physical_generation_victim_count"] for row in rows) == 4
    assert all(row["action_accounting_complete"] for row in rows)
    assert all(not row["action_conservation"] for row in rows)
    assert rows[0]["overlimit_policy"] == "v5_ranked_prefix"
    assert rows[0]["ranked_fallback_applied"] is True
    assert rows[0]["ranked_fallback_order"] == ["lease-1", "lease-spared"]
    assert rows[0]["ranked_fallback_evaluations"] == 3
    assert rows[0]["release_overshoot_blocks"] == 1
    assert rows[1]["overlimit_policy"] == "release_all"
    assert rows[1]["ranked_fallback_applied"] is False

    monkeypatch.setattr(p4z, "_retention_is_clear", lambda _snapshot: True)
    monkeypatch.setattr(
        p4z.p4v,
        "analyze_snapshot",
        lambda _snapshot: {"revocations_applied": 2},
    )
    decision = p4z.evaluate_baseline_run(
        _baseline_workflow_rows(),
        requests,
        rows,
        [],
        [],
        snapshot,
        {"reset": True},
        {"used_blocks": 0},
        mode,
        coordinators=_baseline_coordinator_rows(),
    )

    assert decision["passed"]
    assert decision["victim_accounting"]["actual_victim_count"] == 2
    assert decision["victim_accounting"]["physical_generation_victim_count"] == 4
    assert decision["victim_accounting"]["actual_reclaimed_blocks"] == 4

    mismatched = copy.deepcopy(snapshot)
    mismatched["continuum_hard_admission_snapshot"]["counters"][
        "hard_admission_action_events"
    ] = 1
    held = p4z.evaluate_baseline_run(
        _baseline_workflow_rows(),
        requests,
        rows,
        [],
        [],
        mismatched,
        {"reset": True},
        {"used_blocks": 0},
        mode,
        coordinators=_baseline_coordinator_rows(),
    )
    assert not held["passed"]
    assert not held["checks"]["hard_action_rows_match_counters"]


def test_baseline_zero_victim_cell_is_valid(monkeypatch):
    mode = p4z.EXPERIMENT_MODES["accl-v5-action-c768"]
    snapshot = {
        "continuum_hard_admission_observations": [],
        "continuum_hard_lease_events": [],
        "continuum_hard_admission_snapshot": {
            "counters": {
                "hard_continuation_state_missing": 0,
                "hard_admission_action_events": 0,
                "hard_admission_action_leases": 0,
                "hard_admission_action_reclaimed_blocks": 0,
            }
        },
        "continuum_hard_scientific_status": {
            "valid": True,
            "first_failure": None,
            "policy_failure_count": 0,
        },
    }
    monkeypatch.setattr(p4z, "_retention_is_clear", lambda _snapshot: True)
    monkeypatch.setattr(
        p4z.p4v,
        "analyze_snapshot",
        lambda _snapshot: {"revocations_applied": 0},
    )
    decision = p4z.evaluate_baseline_run(
        _baseline_workflow_rows(),
        [],
        [],
        [],
        [],
        snapshot,
        {"reset": True},
        {"used_blocks": 0},
        mode,
        coordinators=_baseline_coordinator_rows(),
    )

    assert decision["passed"]
    assert decision["victim_accounting"]["action_count"] == 0
    assert decision["victim_accounting"]["actual_victim_count"] == 0
    assert decision["victim_accounting"]["actual_reclaimed_blocks"] == 0

    held = p4z.evaluate_baseline_run(
        _baseline_workflow_rows(),
        [],
        [],
        [],
        [],
        snapshot,
        {"reset": True},
        {"used_blocks": 0},
        mode,
        coordinators=_baseline_coordinator_rows(
            ["timed out at pressure_probe_observed"]
        ),
    )
    assert not held["passed"]
    assert not held["checks"]["coordinator_protocol_clean"]

    empty_topology = _baseline_coordinator_rows()
    empty_topology[0].update(
        {
            "branches": [],
            "decision_mono": None,
            "selected_program_ids": [],
            "ranking": [],
        }
    )
    held = p4z.evaluate_baseline_run(
        _baseline_workflow_rows(),
        [],
        [],
        [],
        [],
        snapshot,
        {"reset": True},
        {"used_blocks": 0},
        mode,
        coordinators=empty_topology,
    )
    assert not held["passed"]
    assert not held["checks"]["completed_workflow_topology_exact"]

    failed_workflows = _baseline_workflow_rows()
    failed_workflows[0].update(
        {
            "drain_deadline_mono": failed_workflows[0]["frozen_drain_deadline_mono"],
            "workflow_terminal_mono": None,
            "outcome": "timed_out",
            "valid": False,
            "final_report": "",
        }
    )
    included_failure = p4z.evaluate_baseline_run(
        failed_workflows,
        [],
        [],
        [],
        [],
        snapshot,
        {"reset": True},
        {"used_blocks": 0},
        mode,
        coordinators=empty_topology,
    )
    assert included_failure["passed"]
    assert included_failure["failure_count"] == 1
