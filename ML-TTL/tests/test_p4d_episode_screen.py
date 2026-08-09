import pytest

from ml_ttl.p4d_episode_screen import build_episodes, evaluate_rule, screen


def _row(
    request_id: str,
    attempt: int,
    decision_time: float,
    *,
    outcome: str,
    flip: bool,
    repeat: int = 0,
) -> dict:
    return {
        "capture_arm": "oracle_reuse_1000",
        "capture_session_id": f"session-r{repeat}",
        "capture_repeat_index": repeat,
        "actual_outcome": outcome,
        "probe": {
            "attempt_id": f"{attempt}:{request_id}",
            "request_id": request_id,
            "scheduler_step": attempt,
            "decision_time": decision_time,
            "lease_ids": ["lease-a"],
            "counterfactual": {
                "kv_admission_flip": flip,
                "marginal_reclaimable_blocks": 4,
                "effective_capacity_gain": 4,
            },
        },
    }


def test_episode_grouping_conserves_probes_and_orders_attempts():
    rows = [
        _row("head", 2, 1.002, outcome="kv_blocked", flip=True),
        _row("head", 1, 1.000, outcome="kv_blocked", flip=True),
        _row("other", 3, 1.003, outcome="admitted", flip=False),
    ]

    episodes = build_episodes(rows)

    assert sum(episode["probe_count"] for episode in episodes) == 3
    head = next(episode for episode in episodes if episode["request_id"] == "head")
    assert [observation["attempt_index"] for observation in head["observations"]] == [
        1,
        2,
    ]
    assert head["observations"][1]["elapsed_ms"] == pytest.approx(2.0)


def test_two_attempt_rule_removes_only_probes_after_locally_exact_trigger():
    rows = [
        _row("head", 1, 1.000, outcome="kv_blocked", flip=True),
        _row("head", 2, 1.002, outcome="kv_blocked", flip=True),
        _row("head", 3, 1.004, outcome="kv_blocked", flip=True),
        _row("head", 4, 1.006, outcome="admitted", flip=False),
    ]

    result = evaluate_rule(
        build_episodes(rows),
        min_attempts=2,
        min_blocked_ms=1.0,
    )

    assert result["triggered_episodes"] == 1
    assert result["estimated_removed_probes"] == 2
    assert result["estimated_remaining_probes"] == 2
    assert result["triggers"][0]["trigger_attempt_index"] == 2


def test_screen_reports_action_reference_separately():
    parent = [
        _row("head", 1, 1.000, outcome="kv_blocked", flip=True),
        _row("head", 2, 1.002, outcome="kv_blocked", flip=True),
    ]
    action = _row("action-head", 1, 2.000, outcome="admitted", flip=True)
    action["capture_arm"] = "oracle_reuse_revoke_1000"
    action["probe"]["revocation_applied"] = True
    action["probe"]["revoked_lease_ids"] = ["lease-a"]

    result = screen([*parent, action])

    assert result["integrity"]["episode_probe_conservation"] is True
    assert result["coarse_action_reference"] == {
        "probes": 1,
        "actions": 1,
        "released_leases": 1,
    }
