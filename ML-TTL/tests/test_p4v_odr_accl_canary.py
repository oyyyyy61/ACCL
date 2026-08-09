import asyncio

from ml_ttl import accl_control_middleware as control
from ml_ttl import p4v_odr_accl_canary as p4v


class _Message:
    def __init__(self, kind, content):
        self.type = kind
        self.content = content


def test_program_descriptor_preserves_supervisor_and_branch_lineage():
    supervisor = p4v.program_descriptor(
        "supervisor", [_Message("human", "brief")], "workflow"
    )
    legacy_supervisor = p4v.program_descriptor(
        "research_supervisor", [_Message("human", "brief")], "workflow"
    )
    first = p4v.program_descriptor(
        "researcher", [_Message("human", "lithium")], "workflow"
    )
    continuation = p4v.program_descriptor(
        "researcher",
        [_Message("human", "lithium"), _Message("tool", "result")],
        "workflow",
    )
    other = p4v.program_descriptor(
        "researcher", [_Message("human", "sodium")], "workflow"
    )

    assert supervisor[:3] == ("workflow:supervisor", True, 1.0)
    assert legacy_supervisor == supervisor
    assert first[0] == continuation[0]
    assert first[0] != other[0]
    assert first[1:] == continuation[1:]


def test_terminal_state_uses_response_and_online_iteration_budget():
    assert not p4v.terminal_after_response(
        "supervisor", 0, ["think_tool"]
    )
    assert p4v.terminal_after_response(
        "supervisor", 2, ["ConductResearch"]
    )
    assert not p4v.terminal_after_response("researcher", 1, ["frozen_fetch"])
    assert p4v.terminal_after_response("researcher", 2, ["frozen_fetch"])
    assert p4v.terminal_after_response("researcher", 0, [])


def test_lightweight_online_params_match_current_adapter():
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    actual = p4v.build_online_kv_params(
        program_id="workflow:branch:one",
        program_order=2,
        turn_index=1,
        continuing=True,
        node="researcher",
        ttl_ms=p4v.RESEARCHER_TTL_MS,
        prompt_tokens=1025,
        trace_file="/tmp/p4v-test.jsonl",
    )
    expected = CurrentVLLMContinuumAdapter(block_size=16).build_kv_params(
        program_id="workflow:branch:one",
        program_order=2,
        turn_index=1,
        total_turns=64,
        tool_name="researcher",
        ttl_ms=p4v.RESEARCHER_TTL_MS,
        mode="odr_accl_observe",
        prompt_tokens=1025,
        trace_file="/tmp/p4v-test.jsonl",
        ttl_decision={
            "source": "odr_online_topology",
            "node": "researcher",
            "continuing_prefix_program": True,
        },
        hard_lease_enabled=True,
        hard_lease_arrival_max_ms=p4v.POST_ARRIVAL_CAP_MS,
        hard_lease_logical_ttl_ms=p4v.RESEARCHER_TTL_MS,
        hard_lease_event_time_enabled=True,
        hard_lease_initial_continuation_state="critical_pending",
        hard_lease_initial_continuation_latched=True,
        hard_lease_critical_path_weight=1.0,
        hard_admission_policy=p4v.POLICY,
        hard_admission_episode_min_attempts=2,
        hard_admission_episode_min_blocked_ms=0.0,
        hard_admission_subset_limit=p4v.SUBSET_LIMIT,
        run_id=p4v.RUN_ID,
        phase=p4v.PHASE,
    )

    assert actual == expected


def test_online_params_accept_explicit_experiment_identity():
    params = p4v.build_online_kv_params(
        program_id="workflow:branch:one",
        program_order=2,
        turn_index=1,
        continuing=True,
        node="researcher",
        ttl_ms=p4v.RESEARCHER_TTL_MS,
        prompt_tokens=1025,
        trace_file="/tmp/p4w-test.jsonl",
        run_id="p4w-run",
        phase="p4w-phase",
    )

    assert params["offload_run_id"] == "p4w-run"
    assert params["offload_phase"] == "p4w-phase"


def test_snapshot_analysis_counts_mixed_shadow_divergence():
    zero = {
        "lease_ids": ["dead"],
        "confirmed_pending_lease_count": 0,
        "critical_pending_lease_count": 0,
        "critical_path_weight": 0.0,
        "counterfactual": {"kv_admission_flip": True},
    }
    critical = {
        "lease_ids": ["critical"],
        "confirmed_pending_lease_count": 0,
        "critical_pending_lease_count": 1,
        "critical_path_weight": 1.0,
        "counterfactual": {"kv_admission_flip": True},
    }
    snapshot = {
        "continuum_hard_lease_events": [
            {"event_type": "acquired", "lease_id": "one"},
            {"event_type": "acquired", "lease_id": "one"},
            {"event_type": "acquired", "lease_id": "two"},
            {"event_type": "terminal", "lease_id": "one"},
        ],
        "continuum_hard_admission_observations": [
            {
                "blocking_reason": "kv_blocks",
                "probe": {
                    "subset_enumeration_complete": True,
                    "counterfactual": {"kv_admission_flip": True},
                    "subset_counterfactuals": [zero, critical],
                    "ttl_value_selected_subset_lease_ids": ["critical"],
                    "critical_path_selected_subset_lease_ids": ["dead"],
                    "revocation_applied": False,
                    "progress_fallback_applied": False,
                },
            }
        ],
    }

    summary = p4v.analyze_snapshot(snapshot)

    assert summary["selector_comparable_actions"] == 1
    assert summary["mixed_selector_actions"] == 1
    assert summary["v3_v4_divergences"] == 1
    assert summary["max_active_leases_from_events"] == 2
    assert summary["revocations_applied"] == 0
    assert summary["admission_outcomes"] == {"None": 1}


class _Engine:
    async def get_kv_cache_snapshot(self):
        return {"events": 2}

    async def reset_prefix_cache(self, reset_running, reset_connector):
        assert not reset_running
        assert not reset_connector
        return True

    async def update_continuation_lease_state(self, *args):
        return {"status": "released", "args": list(args)}


def test_control_dispatch_forwards_terminal_update():
    payload = {
        "run_id": "run",
        "phase": "phase",
        "workflow_id": "workflow",
        "expected_child_turn_index": 3,
        "state": "terminal_confirmed",
        "event_mono": 10.5,
        "critical_path_weight": 0.0,
    }

    result = asyncio.run(
        control.dispatch_control(
            _Engine(), "/accl-control/continuation-state", payload
        )
    )

    assert result["status"] == "released"
    assert result["args"] == [
        "run",
        "phase",
        "workflow",
        3,
        "terminal_confirmed",
        10.5,
        0.0,
    ]
