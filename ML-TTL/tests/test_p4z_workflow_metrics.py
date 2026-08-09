from __future__ import annotations

import pytest
from ml_ttl import p4z_workflow_metrics as metrics


def test_linear_percentile_matches_frozen_interpolation() -> None:
    assert metrics.linear_percentile([10.0, 20.0], 0.95) == pytest.approx(19.5)
    with pytest.raises(ValueError, match="must not be empty"):
        metrics.linear_percentile([], 0.95)


def test_baseline_summary_uses_failure_deadline_and_pooled_denominators() -> None:
    sessions = [
        {
            "session_id": "s1",
            "observation_start_mono": 100.0,
            "observation_end_mono": 110.0,
        }
    ]
    workflows = [
        {
            "session_id": "s1",
            "workflow_id": "w-complete",
            "workflow_submit_mono": 100.0,
            "workflow_terminal_mono": 102.0,
            "drain_deadline_mono": 110.0,
            "outcome": "completed",
            "valid": True,
            "effective_prompt_tokens": 100,
        },
        {
            "session_id": "s1",
            "workflow_id": "w-failed",
            "workflow_submit_mono": 100.0,
            "workflow_terminal_mono": 103.0,
            "drain_deadline_mono": 110.0,
            "outcome": "failed",
            "valid": False,
            "effective_prompt_tokens": 100,
        },
    ]
    requests = [
        {
            "request_id": "r1",
            "session_id": "s1",
            "workflow_id": "w-complete",
            "scheduler_add_request_mono": 100.0,
            "first_admission_mono": 100.2,
            "drain_deadline_mono": 110.0,
            "kv_blocked_before_admission": False,
            "prompt_tokens": 100,
            "cached_prompt_tokens": 30,
            "is_continuation": False,
            "role": "supervisor",
            "wait_class": "immediate_child_pending",
        },
        {
            "request_id": "r2",
            "session_id": "s1",
            "workflow_id": "w-failed",
            "scheduler_add_request_mono": 109.0,
            "first_admission_mono": None,
            "drain_deadline_mono": 110.0,
            "kv_blocked_before_admission": True,
            "prompt_tokens": 40,
            "cached_prompt_tokens": 50,
            "is_continuation": True,
            "node": "researcher",
            "dependency_wait_class": "fanout_join_pending",
        },
    ]

    summary = metrics.summarize_workflow_baseline(
        requests,
        workflows,
        sessions,
        slo_jct_ms=2500.0,
        acted_pressure_rows=[
            {
                "attempt_id": "a1",
                "request_id": "r2",
                "decision_time": 109.4,
                "episode_blocked_ms": 400.0,
            }
        ],
    )

    assert summary["requests"]["admission_wait_all"] == {
        "count": 2,
        "p50_ms": pytest.approx(600.0),
        "p95_ms": pytest.approx(960.0),
    }
    assert summary["requests"]["admission_wait_kv_blocked"]["p95_ms"] == 1000.0
    assert summary["requests"]["censored_count"] == 1
    assert summary["requests"]["admission_denominator_count"] == 2
    assert summary["requests"]["pre_scheduler_failure_count"] == 0
    assert summary["requests"]["token_telemetry_complete"] is True
    assert summary["requests"]["computed_prompt_tokens"] == 70
    assert summary["requests"]["continuation_computed_prompt_tokens"] == 0
    breakdown = summary["requests"]["recompute_breakdown"]
    assert breakdown["role"]["supervisor"]["computed_prompt_tokens"] == 70
    assert breakdown["role"]["researcher"]["computed_prompt_tokens"] == 0
    assert (
        breakdown["wait_class"]["fanout_join_pending"][
            "continuation_computed_prompt_tokens"
        ]
        == 0
    )
    assert breakdown["workflow"]["w-complete"]["computed_prompt_tokens"] == 70
    assert summary["workflows"]["submitted"] == 2
    assert summary["workflows"]["completed"] == 1
    assert summary["workflows"]["failed"] == 1
    assert summary["workflows"]["truncated"] == 0
    assert summary["workflows"]["cancelled"] == 0
    assert summary["workflows"]["timed_out"] == 0
    assert summary["workflows"]["failure_inclusive_jct_ms_mean"] == 6000.0
    assert summary["workflows"]["failure_inclusive_jct_ms_p95"] == 9600.0
    assert summary["sessions"]["throughput_workflows_per_s"] == 0.1
    assert summary["sessions"]["slo_goodput_workflows_per_s"] == 0.1
    assert summary["acted_pressure"]["decision_to_admission_wait"][
        "p95_ms"
    ] == pytest.approx(600.0)
    assert summary["acted_pressure"]["pre_decision_blocked"]["p95_ms"] == 400.0
    assert summary["acted_pressure"]["events"] == [
        {
            "action_id": "a1",
            "request_id": "r2",
            "decision_to_admission_ms": pytest.approx(600.0),
            "pre_decision_blocked_ms": 400.0,
            "censored": True,
        }
    ]
    assert summary["compute_amplification"] == {
        "computed_prompt_tokens": 70,
        "effective_prompt_tokens": 200,
        "ratio": 0.35,
        "defined": True,
        "token_telemetry_complete": True,
        "effective_prompt_token_telemetry_complete": True,
    }


def test_failed_pre_scheduler_request_preserves_workflow_metrics() -> None:
    summary = metrics.summarize_workflow_baseline(
        [
            {
                "request_id": "r-failed",
                "session_id": "s1",
                "workflow_id": "w1",
                "scheduler_add_request_mono": None,
                "first_admission_mono": None,
                "drain_deadline_mono": 10.0,
                "kv_blocked_before_admission": None,
                "prompt_tokens": None,
                "cached_prompt_tokens": None,
                "is_continuation": True,
                "node": "researcher",
                "failure": True,
            }
        ],
        [
            {
                "session_id": "s1",
                "workflow_id": "w1",
                "workflow_submit_mono": 1.0,
                "workflow_terminal_mono": None,
                "drain_deadline_mono": 10.0,
                "outcome": "failed",
                "valid": False,
                "effective_prompt_tokens": 42,
            }
        ],
        [
            {
                "session_id": "s1",
                "observation_start_mono": 1.0,
                "observation_end_mono": 10.0,
            }
        ],
        slo_jct_ms=1000.0,
    )

    assert summary["workflows"]["failure_inclusive_jct_ms_mean"] == 9000.0
    assert summary["sessions"]["throughput_workflows_per_s"] == 0.0
    assert summary["requests"]["count"] == 1
    assert summary["requests"]["admission_denominator_count"] == 0
    assert summary["requests"]["pre_scheduler_failure_count"] == 1
    assert summary["requests"]["admission_telemetry_missing_count"] == 1
    assert summary["requests"]["blocked_telemetry_missing_count"] == 1
    assert summary["requests"]["prompt_token_telemetry_missing_count"] == 1
    assert summary["requests"]["cached_token_telemetry_missing_count"] == 1
    assert summary["requests"]["token_telemetry_missing_count"] == 1
    assert summary["compute_amplification"]["defined"] is False
    assert summary["compute_amplification"]["token_telemetry_complete"] is False


def test_unsuccessful_rows_keep_available_telemetry_and_freeze_deadlines() -> None:
    summary = metrics.summarize_workflow_baseline(
        [
            {
                "request_id": "r-truncated",
                "session_id": "s1",
                "workflow_id": "w-truncated",
                "scheduler_add_request_mono": 1.5,
                "first_admission_mono": 1.6,
                "drain_deadline_mono": 10.0,
                "kv_blocked_before_admission": None,
                "prompt_tokens": 100,
                "cached_prompt_tokens": None,
                "is_continuation": True,
                "truncated": True,
            },
            {
                "request_id": "r-timed-out",
                "session_id": "s1",
                "workflow_id": "w-timed-out",
                "scheduler_add_request_mono": None,
                "first_admission_mono": None,
                "drain_deadline_mono": 10.0,
                "kv_blocked_before_admission": False,
                "prompt_tokens": None,
                "cached_prompt_tokens": 20,
                "is_continuation": True,
                "request_outcome": "timed_out",
            },
        ],
        [
            {
                "session_id": "s1",
                "workflow_id": "w-truncated",
                "workflow_submit_mono": 1.0,
                "workflow_terminal_mono": 3.0,
                "drain_deadline_mono": 10.0,
                "outcome": "truncated",
                "valid": False,
                "effective_prompt_tokens": None,
            },
            {
                "session_id": "s1",
                "workflow_id": "w-timed-out",
                "workflow_submit_mono": 2.0,
                "workflow_terminal_mono": None,
                "drain_deadline_mono": 10.0,
                "outcome": "timed_out",
                "valid": False,
                "effective_prompt_tokens": 50,
            },
            {
                "session_id": "s1",
                "workflow_id": "w-late-completion",
                "workflow_submit_mono": 3.0,
                "workflow_terminal_mono": 9.5,
                "drain_deadline_mono": 9.0,
                "outcome": "completed",
                "valid": True,
                "effective_prompt_tokens": 100,
            },
        ],
        [
            {
                "session_id": "s1",
                "observation_start_mono": 0.0,
                "observation_end_mono": 10.0,
            }
        ],
        slo_jct_ms=10_000.0,
    )

    requests = summary["requests"]
    assert requests["unsuccessful_count"] == 2
    assert requests["truncated_count"] == 1
    assert requests["timed_out_count"] == 1
    assert requests["admission_denominator_count"] == 1
    assert requests["admission_telemetry_missing_count"] == 1
    assert requests["blocked_telemetry_count"] == 1
    assert requests["blocked_telemetry_missing_count"] == 1
    assert requests["prompt_tokens"] == 100
    assert requests["prompt_token_telemetry_count"] == 1
    assert requests["prompt_token_telemetry_missing_count"] == 1
    assert requests["cached_prompt_tokens"] == 20
    assert requests["cached_token_telemetry_count"] == 1
    assert requests["cached_token_telemetry_missing_count"] == 1
    assert requests["token_telemetry_count"] == 0
    assert requests["token_telemetry_missing_count"] == 2
    assert requests["computed_prompt_tokens_per_request"] is None
    assert requests["continuation_cached_prompt_tokens"] == 20

    workflows = summary["workflows"]
    assert workflows["valid_completed"] == 0
    assert workflows["invalid_completed"] == 1
    assert workflows["deadline_missed"] == 1
    assert workflows["failure_inclusive_jct_ms_mean"] == pytest.approx(23_000.0 / 3.0)
    assert workflows["failure_inclusive_jct_ms_p95"] == 8900.0
    assert workflows["effective_prompt_tokens"] == 150
    assert workflows["effective_prompt_token_telemetry_count"] == 2
    assert workflows["effective_prompt_token_telemetry_missing_count"] == 1
    assert workflows["effective_prompt_token_telemetry_complete"] is False
    assert summary["sessions"]["throughput_workflows_per_s"] == 0.0
    assert summary["sessions"]["slo_good_workflows"] == 0
    assert summary["sessions"]["slo_goodput_workflows_per_s"] == 0.0
    assert summary["compute_amplification"]["ratio"] is None
    assert summary["compute_amplification"]["defined"] is False
    assert (
        summary["compute_amplification"]["effective_prompt_token_telemetry_complete"]
        is False
    )


def test_actions_report_conservation_and_only_evidence_backed_lineage() -> None:
    rows = [
        {
            "attempt_id": "a1",
            "selected_subset_lease_ids": ["l1", "l2"],
            "revoked_lease_ids": ["l1", "l3"],
            "revoked_marginal_reclaimable_blocks": 3,
        }
    ]

    summary = metrics.summarize_actions(rows, lease_to_program={"l1": "p1", "l3": "p2"})

    assert summary["action_count"] == 1
    assert summary["distinct_applied_lease_victims"] == 2
    assert summary["affected_programs"] == 2
    assert summary["actual_reclaimed_blocks"] == 3
    assert summary["observed_reclaimed_physical_block_generations"] is None
    assert summary["selector_applied_conserved"] is False
    assert summary["selector_applied_mismatch_action_ids"] == ["a1"]
    assert [row["status"] for row in summary["lineage"]] == [
        "unattributed",
        "unattributed",
    ]


def test_action_reclaim_and_release_acknowledgement_accounting() -> None:
    summary = metrics.summarize_actions(
        [
            {
                "attempt_id": "a-accounted",
                "selected_subset_lease_ids": ["l1", "l2"],
                "predicted_marginal_reclaimable_blocks": 4,
                "revoked_lease_ids": ["l1", "l2"],
                "applied_revoked_lease_count": 2,
                "revoked_marginal_reclaimable_blocks": 3,
                "release_acknowledgements": {
                    "l1": {"acknowledged": True},
                    "l2": {"acknowledged": True},
                },
                "release_acknowledged_lease_count": 2,
            }
        ],
        lease_to_program={"l1": "p1", "l2": "p2"},
    )

    assert summary["predicted_marginal_reclaimable_blocks"] == 4
    assert summary["release_acknowledged_lease_ids"] == ["l1", "l2"]
    assert summary["release_acknowledged_lease_count"] == 2
    assert summary["applied_revoked_lease_ids"] == ["l1", "l2"]
    assert summary["applied_revoked_lease_count"] == 2
    assert summary["actual_reclaimed_blocks"] == 3
    assert summary["selector_applied_conserved"] is True
    assert summary["release_acknowledgement_applied_conserved"] is True

    mismatch = metrics.summarize_actions(
        [
            {
                "attempt_id": "a-unacknowledged",
                "selected_subset_lease_ids": ["l1"],
                "revoked_lease_ids": ["l1"],
                "revoked_marginal_reclaimable_blocks": 1,
                "release_acknowledgements": {
                    "l1": {"acknowledged": False},
                },
            }
        ],
        lease_to_program={"l1": "p1"},
    )
    assert mismatch["action_count"] == 1
    assert mismatch["release_acknowledgement_applied_conserved"] is False
    assert mismatch["release_acknowledgement_mismatch_action_ids"] == [
        "a-unacknowledged"
    ]

    unknown = metrics.summarize_actions(
        [{"attempt_id": "a-unknown", "selected_subset_lease_ids": []}]
    )
    assert unknown["predicted_marginal_reclaimable_blocks"] is None
    assert unknown["release_acknowledged_lease_ids"] is None
    assert unknown["applied_revoked_lease_ids"] is None
    assert unknown["actual_reclaimed_blocks"] is None
    assert unknown["release_acknowledgement_applied_conserved"] is None


def test_paired_repeat_deltas_require_exact_pairs_and_mark_zero_denominator() -> None:
    candidate = [
        {"repeat_block_id": "r2", "jct": 8.0},
        {"repeat_block_id": "r1", "jct": 0.0},
    ]
    baseline = [
        {"repeat_block_id": "r1", "jct": 0.0},
        {"repeat_block_id": "r2", "jct": 10.0},
    ]

    paired = metrics.paired_repeat_deltas(candidate, baseline, ["jct"])

    assert [row["repeat_block_id"] for row in paired] == ["r1", "r2"]
    assert paired[0]["metrics"]["jct"]["percent_delta"] is None
    assert (
        paired[0]["metrics"]["jct"]["percent_delta_undefined_reason"] == "baseline_zero"
    )
    assert paired[1]["metrics"]["jct"]["delta"] == -2.0
    assert paired[1]["metrics"]["jct"]["percent_delta"] == -20.0

    with pytest.raises(ValueError, match="must match exactly"):
        metrics.paired_repeat_deltas(candidate[:1], baseline, ["jct"])


def test_paired_cluster_bootstrap_is_deterministic_and_pools_failure_rows() -> None:
    accl = [
        {
            "repeat_block_id": "b2",
            "workflow_jct_ms": [30.0],
            "valid_completed": 0,
            "slo_good": 0,
            "observation_wall_s": 9.0,
            "admission_wait_ms": [5.0],
            "continuation_computed_tokens": 30,
            "all_computed_tokens": 40,
            "token_telemetry_complete": True,
            "effective_prompt_tokens": 80,
            "effective_prompt_token_telemetry_complete": True,
            "actual_victim_count": 101,
        },
        {
            "repeat_block_id": "b1",
            "workflow_jct_ms": [10.0, 100.0],
            "valid_completed": 1,
            "slo_good": 1,
            "observation_wall_s": 1.0,
            "admission_wait_ms": [1.0, 9.0],
            "continuation_computed_tokens": 10,
            "all_computed_tokens": 20,
            "token_telemetry_complete": True,
            "effective_prompt_tokens": 40,
            "effective_prompt_token_telemetry_complete": True,
            "actual_victim_count": 11,
        },
    ]
    baseline = [
        {
            "repeat_block_id": "b1",
            "workflow_jct_ms": [20.0, 90.0],
            "valid_completed": 1,
            "slo_good": 0,
            "observation_wall_s": 2.0,
            "admission_wait_ms": [2.0, 8.0],
            "continuation_computed_tokens": 5,
            "all_computed_tokens": 15,
            "token_telemetry_complete": True,
            "effective_prompt_tokens": 30,
            "effective_prompt_token_telemetry_complete": True,
            "actual_victim_count": 10,
        },
        {
            "repeat_block_id": "b2",
            "workflow_jct_ms": [40.0],
            "valid_completed": 1,
            "slo_good": 1,
            "observation_wall_s": 8.0,
            "admission_wait_ms": [4.0],
            "continuation_computed_tokens": 25,
            "all_computed_tokens": 35,
            "token_telemetry_complete": True,
            "effective_prompt_tokens": 70,
            "effective_prompt_token_telemetry_complete": True,
            "actual_victim_count": 100,
        },
    ]

    result = metrics.paired_cluster_bootstrap(accl, baseline, draws=200, seed=17)
    reordered = metrics.paired_cluster_bootstrap(
        list(reversed(accl)), list(reversed(baseline)), draws=200, seed=17
    )

    assert result == reordered
    assert result["repeat_block_ids"] == ["b1", "b2"]
    point = result["metrics"]
    assert point["failure_inclusive_jct_ms_mean"]["accl"] == pytest.approx(140.0 / 3.0)
    assert point["failure_inclusive_jct_ms_p95"]["accl"] == pytest.approx(93.0)
    assert point["throughput_workflows_per_s"]["accl"] == 0.1
    assert point["slo_goodput_workflows_per_s"]["accl"] == 0.1
    assert point["admission_wait_p95_ms"]["accl"] == pytest.approx(8.6)
    assert point["continuation_computed_tokens"]["accl"] == 40
    assert point["all_computed_tokens"]["accl"] == 60
    assert point["compute_amplification"]["accl"] == 0.5
    assert point["actual_victim_count"]["absolute_delta_95ci"] == [2.0, 2.0]

    with pytest.raises(ValueError, match="must match exactly"):
        metrics.paired_cluster_bootstrap(accl[:1], baseline, draws=10, seed=17)


def test_paired_cluster_bootstrap_marks_zero_baseline_percent_interval_na() -> None:
    shared = {
        "repeat_block_id": "b1",
        "workflow_jct_ms": [10.0],
        "valid_completed": 1,
        "slo_good": 1,
        "observation_wall_s": 1.0,
        "admission_wait_ms": [2.0],
        "continuation_computed_tokens": 1,
        "all_computed_tokens": 2,
        "token_telemetry_complete": True,
        "effective_prompt_tokens": 4,
        "effective_prompt_token_telemetry_complete": True,
    }

    result = metrics.paired_cluster_bootstrap(
        [{**shared, "actual_victim_count": 1}],
        [{**shared, "actual_victim_count": 0}],
        draws=25,
        seed=3,
    )

    victims = result["metrics"]["actual_victim_count"]
    assert victims["absolute_delta"] == 1.0
    assert victims["absolute_delta_95ci"] == [1.0, 1.0]
    assert victims["percent_delta"] is None
    assert victims["percent_delta_95ci"] is None
    assert victims["percent_delta_undefined_reason"] == "baseline_zero"
    assert victims["percent_delta_95ci_undefined_reason"] == "baseline_zero"


def test_paired_cluster_bootstrap_scopes_incomplete_token_coverage() -> None:
    complete = {
        "repeat_block_id": "b1",
        "workflow_jct_ms": [10.0],
        "valid_completed": 1,
        "slo_good": 1,
        "observation_wall_s": 2.0,
        "admission_wait_ms": [3.0],
        "continuation_computed_tokens": 2,
        "all_computed_tokens": 4,
        "token_telemetry_complete": True,
        "effective_prompt_tokens": 8,
        "effective_prompt_token_telemetry_complete": True,
        "actual_victim_count": 1,
    }

    token_incomplete = metrics.paired_cluster_bootstrap(
        [{**complete, "token_telemetry_complete": False}],
        [complete],
        draws=10,
        seed=5,
    )

    for metric_name in (
        "continuation_computed_tokens",
        "all_computed_tokens",
        "compute_amplification",
    ):
        metric = token_incomplete["metrics"][metric_name]
        assert metric["accl"] is None
        assert metric["absolute_delta"] is None
        assert metric["absolute_delta_95ci"] is None
        assert metric["absolute_delta_95ci_undefined_reason"] == ("metric_unavailable")
    for metric_name in (
        "failure_inclusive_jct_ms_mean",
        "throughput_workflows_per_s",
        "admission_wait_p95_ms",
        "actual_victim_count",
    ):
        metric = token_incomplete["metrics"][metric_name]
        assert metric["accl"] is not None
        assert metric["absolute_delta_95ci"] == [0.0, 0.0]

    effective_incomplete = metrics.paired_cluster_bootstrap(
        [
            {
                **complete,
                "effective_prompt_token_telemetry_complete": False,
            }
        ],
        [complete],
        draws=10,
        seed=5,
    )
    assert effective_incomplete["metrics"]["continuation_computed_tokens"]["accl"] == 2
    assert effective_incomplete["metrics"]["all_computed_tokens"]["accl"] == 4
    assert effective_incomplete["metrics"]["compute_amplification"]["accl"] is None


def test_baseline_rejects_negative_token_accounting() -> None:
    with pytest.raises(ValueError, match="cached_prompt_tokens must be non-negative"):
        metrics.summarize_workflow_baseline(
            [
                {
                    "request_id": "r1",
                    "session_id": "s1",
                    "workflow_id": "w1",
                    "scheduler_add_request_mono": 1.0,
                    "first_admission_mono": 1.1,
                    "drain_deadline_mono": 2.0,
                    "kv_blocked_before_admission": False,
                    "prompt_tokens": 1,
                    "cached_prompt_tokens": -1,
                    "is_continuation": False,
                }
            ],
            [
                {
                    "session_id": "s1",
                    "workflow_id": "w1",
                    "workflow_submit_mono": 1.0,
                    "workflow_terminal_mono": 1.5,
                    "drain_deadline_mono": 2.0,
                    "outcome": "completed",
                    "valid": True,
                    "effective_prompt_tokens": 1,
                }
            ],
            [
                {
                    "session_id": "s1",
                    "observation_start_mono": 1.0,
                    "observation_end_mono": 2.0,
                }
            ],
            slo_jct_ms=1000.0,
        )
