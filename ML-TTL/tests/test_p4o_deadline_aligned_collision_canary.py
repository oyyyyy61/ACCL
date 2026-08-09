from __future__ import annotations

from pathlib import Path

from ml_ttl import p4o_deadline_aligned_collision_canary as p4o


def _gain_summary(margin_ms: float = 3.0) -> dict:
    repeats = [
        {
            "repeat_index": repeat,
            "computed_token_delta": -768,
            "cached_token_delta": 768,
        }
        for repeat in range(4)
    ]
    attribution = [
        {
            "repeat_index": repeat,
            "complete": True,
            "legacy_roles_value_equivalent": True,
            "other_roles_unchanged": True,
            "victim_group_computed_token_delta": -768,
            "victim_group_cached_token_delta": 768,
        }
        for repeat in range(4)
    ]
    semantics = []
    for session in range(8):
        for ttl_ms in (20.0, 20.0, 40.0):
            acquired = 100.0 + session
            semantics.append(
                {
                    "protected_source_role": True,
                    "lease_acquired_mono_s": acquired,
                    "client_submit_mono_s": acquired
                    + (ttl_ms - margin_ms) / 1000.0,
                    "logical_ttl_ms": ttl_ms,
                }
            )
    return {
        "repeat_comparisons": repeats,
        "paired_agent_attribution": attribution,
        "comparison": {
            "computed_token_delta": -3072,
            "cached_token_delta": 3072,
        },
        "continuation_semantics": semantics,
    }


def test_p4n_parent_and_sources_are_frozen() -> None:
    assert p4o.p4n.p4m.p4l.p4b._sha256(p4o.P4N_CONFIG) == p4o.P4N_CONFIG_SHA256
    assert p4o.p4n.p4m.p4l.p4b._sha256(p4o.P4N_RESULT) == p4o.P4N_RESULT_SHA256
    assert (
        p4o.p4n.p4m.p4l.p4b._sha256(p4o.P4N_DECISION)
        == p4o.P4N_DECISION_SHA256
    )
    assert (
        p4o.p4n.p4m.p4l.p4b._sha256(p4o.P4N_MANIFEST)
        == p4o.P4N_MANIFEST_SHA256
    )
    assert (
        p4o.p4n.p4m.p4l.p4b._sha256(p4o.P4N_SOURCE_MANIFEST)
        == p4o.P4N_SOURCE_MANIFEST_SHA256
    )
    assert p4o._parent_source_drift() == {}
    assert p4o._parent_realized_gain_exact(p4o._read_json(p4o.P4N_RESULT))
    paths = p4o._source_paths()
    assert Path(p4o.__file__) in paths
    assert p4o.PROJECT_ROOT / "tests/test_p4o_deadline_aligned_collision_canary.py" in paths
    assert p4o.P4N_RESULT in paths


def test_patch_context_changes_only_protocol_parameters_and_restores() -> None:
    p4l = p4o.p4n.p4m.p4l
    original_run_id = p4o.p4n.RUN_ID
    original_release_delay = p4l.ACTION_RELEASE_DELAY_MS
    original_expected_delta = p4l.EXPECTED_CONTINUATION_DELTA_TOKENS
    with p4o._patched_p4n():
        assert p4o.p4n.RUN_ID == p4o.RUN_ID
        assert p4l.ACTION_RELEASE_DELAY_MS == 7.0
        assert p4l.EXPECTED_CONTINUATION_DELTA_TOKENS == 768
    assert p4o.p4n.RUN_ID == original_run_id
    assert p4l.ACTION_RELEASE_DELAY_MS == original_release_delay
    assert p4l.EXPECTED_CONTINUATION_DELTA_TOKENS == original_expected_delta


def test_realized_gain_and_deadline_margin_helpers() -> None:
    summary = _gain_summary(3.0)
    assert p4o._realized_gain_exact(summary)
    margins = p4o._protected_deadline_margins_ms(summary)
    assert len(margins) == 24
    assert min(margins) > 2.99

    summary["repeat_comparisons"][0]["computed_token_delta"] = -1008
    assert not p4o._realized_gain_exact(summary)


def test_evaluate_requires_two_ms_deadline_margin(monkeypatch) -> None:
    def base_evaluate(summary, sessions, environment):
        return {
            "status": "GO_P4N_ENGINE_FENCED_COLLISION",
            "integrity_checks": {"base_integrity": True},
            "signal_checks": {
                "pooled_computed_reduction_exact_4032": True,
            },
            "integrity_passed": True,
            "mechanism_signal_passed": True,
            "performance_signal_passed": True,
        }

    monkeypatch.setattr(p4o, "_BASE_EVALUATE", base_evaluate)
    passed = p4o.evaluate(_gain_summary(3.0), [], {})
    assert passed["status"] == "GO_P4O_DEADLINE_ALIGNED_COLLISION"
    assert passed["minimum_protected_deadline_margin_ms_observed"] == 3.0
    assert passed["signal_checks"]["pooled_computed_reduction_exact_3072"]
    assert "pooled_computed_reduction_exact_4032" not in passed["signal_checks"]

    held = p4o.evaluate(_gain_summary(1.9), [], {})
    assert held["status"] == "HOLD_P4O_RUNTIME_INTEGRITY"
    assert not held["integrity_checks"]["protected_deadline_margin_at_least_2ms"]
