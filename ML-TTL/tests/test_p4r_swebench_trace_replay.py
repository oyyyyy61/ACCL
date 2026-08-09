from collections import Counter, UserDict

from ml_ttl import p4r_swebench_trace_replay as p4r


class _FakeTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        size = max(16, sum(len(item["content"]) for item in messages) // 8)
        return UserDict({"input_ids": list(range(size))})


def test_load_workflows_extracts_frozen_real_main_turns_and_online_states():
    workflows = p4r.load_workflows(_FakeTokenizer())

    assert [row["workflow_id"] for row in workflows] == list(p4r.WORKFLOW_IDS)
    assert {row["repo"] for row in workflows} == set(p4r.WORKFLOW_REPOS.values())
    assert {
        row["workflow_id"]: len(row["prompt_token_ids"]) for row in workflows
    } == p4r.EXPECTED_TURNS
    assert sum(len(row["prompt_token_ids"]) for row in workflows) == 51
    assert (
        sum(
            state == "critical_pending"
            for row in workflows
            for state in row["online_states"]
        )
        == 45
    )
    assert (
        sum(
            state == "unresolved" for row in workflows for state in row["online_states"]
        )
        == 6
    )
    assert Counter(
        reason
        for row in workflows
        for reason in row["terminal_reasons"]
        if reason is not None
    ) == {"submit_marker": 2, "step_budget": 4}
    assert all(
        len(row["tool_gap_ms"]) == p4r.EXPECTED_TURNS[row["workflow_id"]] - 1
        for row in workflows
    )
    assert all(
        0 < gap < p4r.PHYSICAL_TTL_MS for row in workflows for gap in row["tool_gap_ms"]
    )


def test_selector_payload_excludes_hindsight_fields():
    payload = p4r._ttl_decision(p4r.CANDIDATE_ARM, p4r.WORKFLOW_IDS[0])

    assert set(payload) == {
        "source",
        "controller_arm",
        "workflow_id",
        "real_prompt",
    }
    assert not {
        "outcome",
        "duration_ms",
        "next_arrival",
        "terminal_reason",
        "future_turns",
        "offline_outcomes",
    } & set(payload)


def test_prefix_trie_effective_token_denominator():
    assert p4r._prefix_trie_token_count([[1, 2, 3], [1, 2, 4, 5]]) == 5


def test_arm_and_workflow_orders_are_balanced_across_four_repeats():
    assert p4r.ENGINE["scheduling_policy"] == "priority"
    assert [p4r.arm_order(index) for index in range(4)] == [
        p4r.ARMS,
        tuple(reversed(p4r.ARMS)),
        p4r.ARMS,
        tuple(reversed(p4r.ARMS)),
    ]
    assert p4r.workflow_order(0) == p4r.WORKFLOW_IDS
    assert p4r.workflow_order(1) == p4r.WORKFLOW_IDS
    assert p4r.workflow_order(2) == tuple(reversed(p4r.WORKFLOW_IDS))
    assert p4r.workflow_order(3) == tuple(reversed(p4r.WORKFLOW_IDS))


def _session(arm: str, repeat: int, jct: float, throughput: float):
    workflows = []
    hard_lease_events = []
    active_lease_ids = []
    for workflow_index, workflow_id in enumerate(p4r.WORKFLOW_IDS):
        turns = p4r.EXPECTED_TURNS[workflow_id]
        request_rows = []
        for turn in range(turns):
            terminal_reason = "submit_marker" if workflow_index < 2 else "step_budget"
            is_final = turn == turns - 1
            lease_id = (
                None
                if is_final and terminal_reason == "step_budget"
                else f"lease-{arm}-{repeat}-{workflow_index}-{turn}"
            )
            submit_offset_ms = float(workflow_index * 10 + turn * 1000)
            request_rows.append(
                {
                    "turn_index": turn,
                    "prompt_tokens": 100,
                    "computed_tokens": 80 if arm == p4r.CANDIDATE_ARM else 100,
                    "cached_tokens": 20,
                    "completed": True,
                    "ttft_ms": 900.0 if arm == p4r.CANDIDATE_ARM else 1000.0,
                    "prior_kv_outcome": "reused",
                    "hard_lease_id": lease_id,
                    "initial_critical_path_weight": (
                        1.0 if arm == p4r.CANDIDATE_ARM else 0.0
                    ),
                    "initial_continuation_state": (
                        "critical_pending" if arm == p4r.CANDIDATE_ARM else "unresolved"
                    ),
                    "initial_continuation_latched": False,
                    "submit_offset_ms": submit_offset_ms,
                    "online_source_state": (
                        "unresolved" if is_final else "critical_pending"
                    ),
                }
            )
            if lease_id is not None:
                hard_lease_events.append(
                    {
                        "event_type": "acquired",
                        "lease_id": lease_id,
                        "physical_slot": workflow_index * 16 + turn,
                        "allocation_generation": repeat * 128 + turn + 1,
                        "reason": "source_completed",
                    }
                )
                if not is_final:
                    hard_lease_events.append(
                        {
                            "event_type": "terminal",
                            "lease_id": lease_id,
                            "reason": "arrival_admitted",
                        }
                    )
                elif arm == p4r.CANDIDATE_ARM:
                    hard_lease_events.append(
                        {
                            "event_type": "terminal",
                            "lease_id": lease_id,
                            "reason": "continuation_terminal_confirmed",
                        }
                    )
                else:
                    active_lease_ids.append(lease_id)
        terminal_reason = "submit_marker" if workflow_index < 2 else "step_budget"
        terminal_lease_id = request_rows[-1]["hard_lease_id"]
        terminal_result = (
            {
                "status": "released",
                "state": "terminal_confirmed",
                "lease_id": terminal_lease_id,
            }
            if arm == p4r.CANDIDATE_ARM and terminal_reason == "submit_marker"
            else None
        )
        workflows.append(
            {
                "workflow_id": workflow_id,
                "workflow_jct_ms": jct,
                "effective_prompt_tokens": 100 * turns,
                "request_rows": request_rows,
                "state_rows": [
                    {
                        "source_turn_index": turn,
                        "expected_child_turn_index": turn + 1,
                        "lease_id": request_rows[turn]["hard_lease_id"],
                        "ack_offset_ms": (
                            request_rows[turn + 1]["submit_offset_ms"] - 1.0
                        ),
                        "result": {"status": "updated"},
                    }
                    for turn in range(turns - 1)
                ],
                "terminal_truth_rows": [
                    {
                        "source_turn_index": turns - 1,
                        "lease_id": terminal_lease_id,
                        "terminal_reason": terminal_reason,
                        "truth_available_after_action": True,
                        "terminal_update_requested": terminal_result is not None,
                        "event_offset_ms": (
                            request_rows[-1]["submit_offset_ms"] + 100.0
                            if terminal_result is not None
                            else None
                        ),
                        "ack_offset_ms": (
                            request_rows[-1]["submit_offset_ms"] + 101.0
                            if terminal_result is not None
                            else None
                        ),
                        "probe_latency_ms_upper_bound": (
                            1.0 if terminal_result is not None else None
                        ),
                        "result": terminal_result,
                    }
                ],
            }
        )
    return {
        "session_id": f"r{repeat}-{arm}",
        "arm": arm,
        "repeat_index": repeat,
        "workflow_order": list(p4r.workflow_order(repeat)),
        "workflow_rows": workflows,
        "session_wall_ms": 6000.0 / throughput,
        "throughput_workflows_per_s": throughput,
        "hard_admission_observations": [],
        "hard_counter_delta": {
            "hard_continuation_critical_pending_updates": 45,
            "hard_continuation_pending_late_updates": 0,
            "hard_continuation_terminal_updates": (
                2 if arm == p4r.CANDIDATE_ARM else 0
            ),
            "hard_continuation_state_missing": 0,
            "hard_arrival_event_latched": 0,
            "hard_arrival_event_late": 0,
        },
        "hard_lease_events": hard_lease_events,
        "realized_max_overlap": 4,
        "hard_scientific_status": {"valid": True},
        "hard_retention_after": {
            "active_leases": len(active_lease_ids),
            "active_retention_pointers": len(active_lease_ids),
            "active_recovery_pointers": 0,
            "terminal_event_reservations": len(active_lease_ids),
            "retained_events": 0,
            "active_soft_protections": 0,
        },
    }


def _mixed_observation(session):
    terminal_id = session["workflow_rows"][0]["request_rows"][-1]["hard_lease_id"]
    critical_id = session["workflow_rows"][1]["request_rows"][0]["hard_lease_id"]
    selected_id = terminal_id if session["arm"] == p4r.CANDIDATE_ARM else critical_id
    return {
        "actual_outcome": "admitted",
        "prediction_consistent": True,
        "probe": {
            "revocation_applied": True,
            "selected_subset_lease_ids": [selected_id],
            "revoked_lease_ids": [selected_id],
            "subset_enumeration_complete": True,
            "progress_fallback_applied": False,
            "critical_path_selected_subset_lease_ids": [terminal_id],
            "ttl_value_selected_subset_lease_ids": [critical_id],
            "probe_duration_ns": 1_000_000,
            "subset_counterfactuals": [
                {
                    "lease_ids": [terminal_id],
                    "arrived_lease_count": 0,
                    "critical_pending_lease_count": 0,
                    "confirmed_pending_lease_count": 0,
                    "critical_path_weight": 0.0,
                    "counterfactual": {"kv_admission_flip": True},
                },
                {
                    "lease_ids": [critical_id],
                    "arrived_lease_count": 0,
                    "critical_pending_lease_count": 1,
                    "confirmed_pending_lease_count": 0,
                    "critical_path_weight": (
                        1.0 if session["arm"] == p4r.CANDIDATE_ARM else 0.0
                    ),
                    "counterfactual": {"kv_admission_flip": True},
                },
            ],
        },
    }


def _positive_sessions(with_actions: bool = False):
    sessions = []
    for repeat in range(p4r.REPEATS):
        baseline = _session(p4r.BASELINE_ARM, repeat, 1000.0, 5.0)
        candidate = _session(p4r.CANDIDATE_ARM, repeat, 900.0, 5.5)
        if with_actions:
            baseline["hard_admission_observations"] = [_mixed_observation(baseline)]
            candidate["hard_admission_observations"] = [_mixed_observation(candidate)]
        sessions.extend([baseline, candidate])
    return sessions


def _test_config():
    return p4r._config(p4r.load_workflows(_FakeTokenizer()))


def _final_environment():
    return {
        "final_kv_cache_snapshot": {
            "continuum_hard_retention_snapshot": {
                "active_leases": 0,
                "active_retention_pointers": 0,
                "active_recovery_pointers": 0,
                "terminal_event_reservations": 0,
                "retained_events": 0,
                "active_soft_protections": 0,
            },
            "continuum_hard_lease_events": [],
        }
    }


def _mark_admission_lost(session):
    workflow = session["workflow_rows"][0]
    state = workflow["state_rows"][0]
    state["result"]["status"] = "missing"
    session["hard_counter_delta"]["hard_continuation_critical_pending_updates"] -= 1
    session["hard_counter_delta"]["hard_continuation_state_missing"] += 1
    for event in session["hard_lease_events"]:
        if event["event_type"] == "terminal" and event["lease_id"] == state["lease_id"]:
            event["reason"] = "admission_episode_selective_revocation"
            break
    return state


def test_p4t_fixture_encodes_causal_request_and_terminal_contract():
    baseline = _session(p4r.BASELINE_ARM, 0, 1000.0, 5.0)
    candidate = _session(p4r.CANDIDATE_ARM, 0, 900.0, 5.5)

    assert all(
        request["initial_critical_path_weight"] == 0.0
        for workflow in baseline["workflow_rows"]
        for request in workflow["request_rows"]
    )
    assert all(
        request["initial_critical_path_weight"] == 1.0
        for workflow in candidate["workflow_rows"]
        for request in workflow["request_rows"]
    )
    assert all(
        request["initial_continuation_state"] == "unresolved"
        for workflow in baseline["workflow_rows"]
        for request in workflow["request_rows"]
    )
    assert all(
        request["initial_continuation_state"] == "critical_pending"
        for workflow in candidate["workflow_rows"]
        for request in workflow["request_rows"]
    )
    for session in (baseline, candidate):
        for workflow in session["workflow_rows"]:
            terminal = workflow["terminal_truth_rows"][0]
            final_request = workflow["request_rows"][-1]
            if terminal["terminal_reason"] == "step_budget":
                assert final_request["hard_lease_id"] is None
                assert terminal["lease_id"] is None
            else:
                assert final_request["hard_lease_id"] is not None
                assert terminal["lease_id"] == final_request["hard_lease_id"]
    for workflow in candidate["workflow_rows"]:
        for state in workflow["state_rows"]:
            child = workflow["request_rows"][state["source_turn_index"] + 1]
            assert state["ack_offset_ms"] <= child["submit_offset_ms"]
        terminal = workflow["terminal_truth_rows"][0]
        if terminal["terminal_reason"] == "submit_marker":
            assert terminal["terminal_update_requested"]
            assert terminal["result"] == {
                "status": "released",
                "state": "terminal_confirmed",
                "lease_id": terminal["lease_id"],
            }


def test_summary_reports_cost_slo_and_paired_uncertainty():
    summary = p4r.summarize(_positive_sessions())

    assert summary["comparison"]["mean_jct_gain_pct"] == 10.0
    assert summary["comparison"]["throughput_gain_pct"] == 10.0
    assert summary["comparison"]["critical_continuation_recompute_change_pct"] == -20.0
    assert summary["comparison"]["compute_amplification_change_pct"] == -20.0
    assert summary["comparison"]["slo_goodput_gain_pct"] == 10.0
    assert summary["paired_statistics"]["jct_gain_pct"]["n"] == 4
    assert summary["paired_statistics"]["jct_gain_pct"]["ci95_low"] == 10.0


def test_mixed_action_uses_posthoc_truth_and_live_singletons():
    session = _session(p4r.CANDIDATE_ARM, 0, 900.0, 5.5)
    session["hard_admission_observations"] = [_mixed_observation(session)]

    cell = p4r._cell([session])

    assert cell["action_count"] == 1
    assert cell["mixed_comparable_action_count"] == 1
    assert cell["mixed_selector_divergence_count"] == 1
    assert cell["dead_only_selection_action_count"] == 1
    assert cell["terminal_leases_selected_for_release"] == 1
    assert cell["critical_leases_selected_for_release"] == 0
    assert cell["avoidable_critical_release_action_count"] == 0
    assert cell["expected_selector_mismatch_count"] == 0
    assert not cell["critical_signal_false_negative_lease_ids"]


def test_mixed_opportunity_respects_minimum_arrived_class():
    session = _session(p4r.CANDIDATE_ARM, 0, 900.0, 5.5)
    observation = _mixed_observation(session)
    observation["probe"]["subset_counterfactuals"][0]["arrived_lease_count"] = 1
    session["hard_admission_observations"] = [observation]

    cell = p4r._cell([session])

    assert cell["mixed_comparable_action_count"] == 0


def test_live_provisional_weight_protects_critical_before_state_ack():
    session = _session(p4r.CANDIDATE_ARM, 0, 900.0, 5.5)
    observation = _mixed_observation(session)
    critical_subset = observation["probe"]["subset_counterfactuals"][1]
    critical_subset["critical_pending_lease_count"] = 0
    critical_subset["confirmed_pending_lease_count"] = 0
    critical_subset["critical_path_weight"] = 1.0
    session["hard_admission_observations"] = [observation]

    cell = p4r._cell([session])

    assert cell["critical_signal_false_negative_lease_ids"]
    assert not cell["critical_protection_false_negative_lease_ids"]


def test_evaluate_go_allows_baseline_admission_race():
    sessions = _positive_sessions(with_actions=True)
    _mark_admission_lost(sessions[0])
    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config(), _final_environment())

    assert decision["status"] == "GO_P4T_FRESH_CLOSED_LOOP_SWEBENCH"
    assert decision["integrity_passed"]
    assert decision["action_integrity_passed"]
    assert decision["informative_passed"]
    assert decision["selector_passed"]
    assert decision["performance_passed"]
    assert decision["integrity_checks"]["session_retention_terminal_only"]
    assert decision["integrity_checks"]["final_reset_retention_zero"]


def test_evaluate_rejects_progress_fallback():
    sessions = _positive_sessions(with_actions=True)
    probe = sessions[1]["hard_admission_observations"][0]["probe"]
    probe["progress_fallback_applied"] = True
    probe["subset_enumeration_complete"] = False

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["status"] == "HOLD_P4T_ACTION_INTEGRITY"
    assert not decision["action_integrity_passed"]


def test_evaluate_allows_candidate_admission_lost_when_weight_protects():
    sessions = _positive_sessions(with_actions=True)
    _mark_admission_lost(sessions[1])

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["status"] == "GO_P4T_FRESH_CLOSED_LOOP_SWEBENCH"
    assert decision["causal_state_checks"]["candidate_critical_protection_complete"]


def test_evaluate_rejects_candidate_critical_protection_false_negative():
    sessions = _positive_sessions(with_actions=True)
    observation = sessions[1]["hard_admission_observations"][0]
    critical_subset = observation["probe"]["subset_counterfactuals"][1]
    critical_subset["critical_pending_lease_count"] = 0
    critical_subset["confirmed_pending_lease_count"] = 0
    critical_subset["critical_path_weight"] = 0.0

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["status"] == "HOLD_P4T_CAUSAL_STATE"
    assert not decision["causal_state_checks"]["candidate_critical_protection_complete"]


def test_arrival_consumed_missing_state_is_benign():
    sessions = _positive_sessions(with_actions=True)
    workflow = sessions[0]["workflow_rows"][0]
    state = workflow["state_rows"][0]
    state["result"]["status"] = "missing"
    sessions[0]["hard_counter_delta"]["hard_continuation_critical_pending_updates"] -= 1
    sessions[0]["hard_counter_delta"]["hard_continuation_state_missing"] += 1

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["integrity_passed"]
    assert decision["status"] == "GO_P4T_FRESH_CLOSED_LOOP_SWEBENCH"


def test_evaluate_rejects_candidate_ack_after_own_child_submit():
    sessions = _positive_sessions(with_actions=True)
    workflow = sessions[1]["workflow_rows"][0]
    state = workflow["state_rows"][0]
    child = workflow["request_rows"][state["source_turn_index"] + 1]
    state["ack_offset_ms"] = child["submit_offset_ms"] + 1.0

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["status"] == "HOLD_P4T_CAUSAL_STATE"
    assert not decision["causal_state_checks"][
        "candidate_state_rpc_completes_before_own_child"
    ]


def test_p4u_profile_accepts_atomic_latch_with_nonblocking_state_rpc():
    p4r.configure_profile(p4r.P4U_PROFILE)
    try:
        sessions = _positive_sessions(with_actions=True)
        for session in sessions:
            if session["arm"] != p4r.CANDIDATE_ARM:
                continue
            for workflow in session["workflow_rows"]:
                for request in workflow["request_rows"]:
                    request["initial_continuation_latched"] = True
            workflow = session["workflow_rows"][0]
            state = workflow["state_rows"][0]
            child = workflow["request_rows"][state["source_turn_index"] + 1]
            state["ack_offset_ms"] = child["submit_offset_ms"] + 1.0
            session["hard_counter_delta"]["hard_arrival_event_latched"] = 1

        config = _test_config()
        summary = p4r.summarize(sessions)
        decision = p4r.evaluate(sessions, summary, config, _final_environment())

        candidate_mechanism = config["measurement"]["arm_mechanisms"][
            p4r.CANDIDATE_ARM
        ]
        assert candidate_mechanism["initial_continuation_latched"] is True
        assert candidate_mechanism["critical_rpc_completion_before_own_child"] is False
        assert decision["status"] == "GO_P4U_FRESH_CLOSED_LOOP_SWEBENCH"
        assert decision["causal_state_checks"][
            "candidate_nonblocking_state_path_exercised"
        ]
        assert decision["causal_state_checks"][
            "candidate_atomic_eligibility_latch_complete"
        ]
    finally:
        p4r.configure_profile(p4r.P4T_PROFILE)


def test_evaluate_rejects_terminal_lease_contract_violations():
    sessions = _positive_sessions(with_actions=True)
    candidate = sessions[1]
    submit_workflow = candidate["workflow_rows"][0]
    submit_terminal = submit_workflow["terminal_truth_rows"][0]
    submit_terminal["result"]["status"] = "updated"

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["status"] == "HOLD_P4T_INTEGRITY"
    assert not decision["integrity_checks"]["engine_state_counters_exact"]

    sessions = _positive_sessions(with_actions=True)
    budget_workflow = sessions[1]["workflow_rows"][2]
    budget_terminal = budget_workflow["terminal_truth_rows"][0]
    budget_terminal["lease_id"] = "unexpected-budget-lease"
    budget_workflow["request_rows"][-1]["hard_lease_id"] = "unexpected-budget-lease"

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["status"] == "HOLD_P4T_INTEGRITY"
    assert not decision["integrity_checks"]["budget_terminal_no_lease_semantics_exact"]


def test_snapshot_allows_only_terminal_lease_residue():
    sessions = _positive_sessions(with_actions=True)
    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["integrity_checks"]["session_retention_terminal_only"]

    baseline = sessions[0]
    critical_id = baseline["workflow_rows"][0]["request_rows"][0]["hard_lease_id"]
    terminal_id = baseline["workflow_rows"][0]["request_rows"][-1]["hard_lease_id"]
    baseline["hard_lease_events"] = [
        event
        for event in baseline["hard_lease_events"]
        if not (event["event_type"] == "terminal" and event["lease_id"] == critical_id)
    ]
    baseline["hard_lease_events"].append(
        {
            "event_type": "terminal",
            "lease_id": terminal_id,
            "reason": "continuation_terminal_confirmed",
        }
    )

    summary = p4r.summarize(sessions)
    decision = p4r.evaluate(sessions, summary, _test_config())

    assert decision["status"] == "HOLD_P4T_INTEGRITY"
    assert not decision["integrity_checks"]["session_retention_terminal_only"]
