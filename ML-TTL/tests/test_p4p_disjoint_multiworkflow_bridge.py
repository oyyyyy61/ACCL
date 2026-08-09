from __future__ import annotations

from collections import Counter
from pathlib import Path

from ml_ttl import p4p_disjoint_multiworkflow_bridge as p4p


def _selection():
    predictions, _ = p4p.p4k.p4h.frozen_gate_population()
    config = p4p.p4k.p4h.prospective_config()
    blocks = p4p.select_workflow_blocks(config, predictions)
    workflows = [row for block in blocks for row in block]
    return blocks, workflows


def test_selection_is_frozen_disjoint_and_gpu_naive() -> None:
    blocks, workflows = _selection()
    ids = [str(row["workflow_id"]) for row in workflows]
    metrics = p4p._static_block_metrics(blocks)
    assert len(blocks) == 4
    assert all(len(block) == 15 for block in blocks)
    assert len(ids) == len(set(ids)) == 60
    assert not set(ids) & set(p4p.p4k.p4h.EXPECTED_WORKFLOW_IDS)
    assert p4p._selection_sha256(blocks) == p4p.EXPECTED_SELECTION_SHA256
    assert tuple(row["protected_agent_count"] for row in metrics) == (
        25,
        27,
        28,
        27,
    )
    assert tuple(
        row["cross_workflow_same_prefix_different_value_pairs"]
        for row in metrics
    ) == (113, 114, 92, 120)
    expected_strata = {
        "join::fallback": 3,
        "join::retain": 3,
        "race::fallback": 1,
        "race::retain": 4,
        "screen::retain": 4,
    }
    assert all(row["stratum_counts"] == expected_strata for row in metrics)


def test_matrix_uses_four_paired_blocks_with_balanced_arm_position() -> None:
    blocks, workflows = _selection()
    positions = {arm: Counter() for arm in p4p.p4k.ARMS}
    sessions = []
    for repeat_index, block in enumerate(blocks):
        expected_ids = [str(row["workflow_id"]) for row in block]
        assert p4p.workflow_order(workflows, 0, repeat_index) == block
        for arm_position, arm in enumerate(p4p.p4k.arm_order(0, repeat_index)):
            positions[arm][arm_position] += 1
            sessions.append(
                {
                    "repeat_index": repeat_index,
                    "arm": arm,
                    "arm_order": list(p4p.p4k.arm_order(0, repeat_index)),
                    "arm_order_index": arm_position,
                    "workflow_order": expected_ids,
                    "workflow_rows": [
                        {"workflow_id": workflow_id} for workflow_id in expected_ids
                    ],
                    "p4p_workflow_block_index": repeat_index,
                }
            )
    assert all(
        positions[arm] == Counter({0: 2, 1: 2}) for arm in p4p.p4k.ARMS
    )
    assert all(p4p._order_integrity(sessions, workflows).values())


def test_parent_evidence_and_source_chain_are_frozen() -> None:
    sha = p4p.p4k.p4b._sha256
    assert sha(p4p.P4K_CONFIG) == p4p.P4K_CONFIG_SHA256
    assert sha(p4p.P4K_RESULT) == p4p.P4K_RESULT_SHA256
    assert sha(p4p.P4K_DECISION) == p4p.P4K_DECISION_SHA256
    assert sha(p4p.P4K_MANIFEST) == p4p.P4K_MANIFEST_SHA256
    assert sha(p4p.P4K_SOURCE_MANIFEST) == p4p.P4K_SOURCE_MANIFEST_SHA256
    assert sha(p4p.P4O_CONFIG) == p4p.P4O_CONFIG_SHA256
    assert sha(p4p.P4O_RESULT) == p4p.P4O_RESULT_SHA256
    assert sha(p4p.P4O_DECISION) == p4p.P4O_DECISION_SHA256
    assert sha(p4p.P4O_MANIFEST) == p4p.P4O_MANIFEST_SHA256
    assert sha(p4p.P4O_SOURCE_MANIFEST) == p4p.P4O_SOURCE_MANIFEST_SHA256
    assert p4p.p4k._manifest_valid(p4p.P4K_RUN_DIR, p4p.P4K_MANIFEST)
    assert p4p.p4k._manifest_valid(p4p.P4O_RUN_DIR, p4p.P4O_MANIFEST)
    assert p4p._manifest_drift(p4p.P4K_SOURCE_MANIFEST) == {}
    assert p4p._manifest_drift(p4p.P4O_SOURCE_MANIFEST) == {}
    paths = p4p._source_paths()
    assert Path(p4p.__file__) in paths
    assert (
        p4p.PROJECT_ROOT / "tests/test_p4p_disjoint_multiworkflow_bridge.py"
        in paths
    )


def test_patch_context_registers_bridge_protocol_and_restores() -> None:
    original_run_id = p4p.p4k.RUN_ID
    original_repeats = p4p.p4k.REPEATS
    original_select = p4p.p4k.p4h.select_workflows
    original_grace = p4p.p4k.p4e.INGRESS_GRACE_MS
    with p4p._patched_p4k():
        assert p4p.p4k.RUN_ID == p4p.RUN_ID
        assert p4p.p4k.REPEATS == 4
        assert p4p.p4k.EXPECTED_SESSIONS == 8
        assert p4p.p4k.EXPECTED_WORKFLOW_RUNS == 120
        assert p4p.p4k.p4h.select_workflows is p4p.select_workflows
        assert p4p.p4k.p4e.INGRESS_GRACE_MS == 1000.0
    assert p4p.p4k.RUN_ID == original_run_id
    assert p4p.p4k.REPEATS == original_repeats
    assert p4p.p4k.p4h.select_workflows is original_select
    assert p4p.p4k.p4e.INGRESS_GRACE_MS == original_grace


def _evaluation_summary(changed_count: int = 4) -> dict:
    changed_blocks = [0, 1, 2] if changed_count else []
    return {
        "telemetry": {
            "shadow_trace_by_arm": {
                p4p.p4k.LEGACY_ARM: {},
                p4p.p4k.VALUE_ARM: {},
            }
        },
        "comparison": {
            "computed_token_change_pct": -4.0,
            "mean_jct_improvement_pct": 2.0,
            "throughput_change_pct": 1.0,
            "p95_jct_change_pct": -1.0,
        },
        "repeat_comparisons": [
            {"computed_token_delta": value, "mean_jct_improvement_pct": 1.0}
            for value in (-256, -128, 0, 64)
        ],
        "multiworkflow_bridge": {
            "changed_action_count": changed_count,
            "changed_block_count": len(changed_blocks),
            "changed_workflow_count": 3 if changed_count else 0,
            "action_mapping_complete": True,
            "all_value_preserved_useful_children_post_action": bool(
                changed_count
            ),
            "all_value_preserved_useful_children_before_logical_deadline": bool(
                changed_count
            ),
        },
        "selection": {
            "selection_sha256": p4p.EXPECTED_SELECTION_SHA256,
            "prior_gpu_workflow_overlap_count": 0,
        },
        "cells": {
            arm: {"hard_lease_sources": sum(p4p.EXPECTED_HARD_SOURCES_BY_BLOCK)}
            for arm in p4p.p4k.ARMS
        },
    }


def test_evaluator_advances_only_with_cross_block_action_exposure(monkeypatch) -> None:
    def base_evaluate(summary, sessions, environment):
        return {
            "integrity_checks": {
                "base_integrity": True,
                "parent_selection_exact": False,
                "matched_hard_source_counts": False,
            },
            "signal_checks": {
                "both_arms_actions_exercised": True,
                "both_arms_fallback_free": True,
                "both_arms_actions_exact": True,
                "both_arms_same_step_admission": True,
                "four_lease_enumeration_exact_when_exposed": True,
                "candidate_changed_actions_same_cost": True,
                "candidate_value_strictly_lower": True,
                "candidate_hindsight_nonworse": True,
                "candidate_hindsight_strict_total_gain": True,
                "computed_tokens_nonincreasing": True,
                "four_of_six_repeats_avoid_5pct_jct_harm": True,
            },
        }

    monkeypatch.setattr(p4p, "_BASE_EVALUATE", base_evaluate)
    environment = {"p4p_physical_ingress_grace_ms": 1000.0}
    passed = p4p.evaluate(_evaluation_summary(), [], environment)
    assert passed["status"] == "GO_P4P_DISJOINT_MULTIWORKFLOW_BRIDGE"
    assert passed["mechanism_signal_passed"] is True
    assert passed["performance_signal_passed"] is True

    stopped = p4p.evaluate(_evaluation_summary(0), [], environment)
    assert stopped["status"] == "STOP_P4P_NO_NATURAL_TIEBREAK_EXPOSURE"
    assert stopped["worth_continuing"] is False
