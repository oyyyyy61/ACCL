import pytest
from ml_ttl import p4z_adaptive_headroom_development_summary as summary


def _diagnosis_cell(
    *,
    mean_jct_ms,
    p95_jct_ms,
    throughput,
    goodput,
    computed_tokens=100,
    critical_tokens=60,
    off_critical_tokens=30,
    adaptive_headroom_events=0,
    low_value_extra=False,
    critical_extra=False,
):
    return {
        "workflow_metrics": {
            "workflows": {
                "failure_inclusive_jct_ms_mean": mean_jct_ms,
                "failure_inclusive_jct_ms_p95": p95_jct_ms,
            },
            "sessions": {
                "throughput_workflows_per_s": throughput,
                "slo_goodput_workflows_per_s": goodput,
            },
        },
        "computed_tokens_by_path": {
            "all_computed_prompt_tokens": computed_tokens,
            "critical_computed_prompt_tokens": critical_tokens,
            "off_critical_computed_prompt_tokens": off_critical_tokens,
        },
        "scheduler_service": {
            "adaptive_headroom_events": adaptive_headroom_events,
        },
        "action_lineage": {
            "adaptive_extra_is_low_value_off_critical": low_value_extra,
            "adaptive_extra_critical_lease_ids": (
                ["lease-critical"] if critical_extra else []
            ),
        },
    }


def _diagnosis_cells(adaptive):
    return {
        summary.CURRENT_ACCL_MODE: _diagnosis_cell(
            mean_jct_ms=100,
            p95_jct_ms=120,
            throughput=1.0,
            goodput=0.9,
        ),
        summary.ADAPTIVE_HEADROOM_MODE: adaptive,
        summary.CONTINUUM_MODE: _diagnosis_cell(
            mean_jct_ms=130,
            p95_jct_ms=150,
            throughput=0.8,
            goodput=0.7,
        ),
    }


def test_computed_tokens_use_frozen_realized_dag_path_classes():
    coordinators = [
        {
            "workflow_id": "wf-1",
            "selected_program_ids": ["winner"],
            "branches": [
                {"program_id": "winner"},
                {"program_id": "loser-a"},
                {"program_id": "loser-b"},
            ],
        }
    ]
    requests = [
        {
            "request_id": "r1",
            "workflow_id": "wf-1",
            "program_id": "winner",
            "node": "researcher",
            "computed_prompt_tokens": 10,
        },
        {
            "request_id": "r2",
            "workflow_id": "wf-1",
            "program_id": "loser-a",
            "node": "researcher",
            "computed_prompt_tokens": 20,
        },
        {
            "request_id": "r3",
            "workflow_id": "wf-1",
            "program_id": "wf-1:supervisor",
            "node": "supervisor",
            "computed_prompt_tokens": 30,
        },
    ]

    result = summary.classify_computed_tokens(requests, coordinators)

    assert result["critical_computed_prompt_tokens"] == 40
    assert result["off_critical_computed_prompt_tokens"] == 20
    assert result["all_computed_prompt_tokens"] == 60


def test_gpu_sampler_integration_reports_equivalent_seconds_and_energy(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text(
        "2026/08/06 10:00:00.000, 50, 200, 1000\n"
        "2026/08/06 10:00:00.200, 100, 300, 1200\n"
        "2026/08/06 10:00:00.400, 0, 100, 900\n",
        encoding="utf-8",
    )

    result = summary.summarize_gpu_samples(path, submitted_workflows=2)

    assert result["observation_s"] == pytest.approx(0.6)
    assert result["gpu_equivalent_seconds"] == pytest.approx(0.3)
    assert result["gpu_equivalent_seconds_per_workflow"] == pytest.approx(0.15)
    assert result["energy_j"] == pytest.approx(120.0)
    assert result["peak_memory_mib"] == 1200


def test_action_lineage_marks_fan_in_extra_victim_as_critical():
    decision = {
        "target_probe": {
            "adaptive_headroom_extra_lease_ids": ["lease-fanin"],
            "winner_candidate_lease_ids": ["lease-winner"],
            "fanout_join_candidate_lease_ids": ["lease-fanin"],
            "lease_program_turn": {
                "lease-fanin": {"program_id": "wf:supervisor"},
            },
            "pruned_program_ids": ["wf:loser"],
            "decision_precedes_final_topk": False,
        },
        "victim_accounting": {
            "actual_victim_count": 2,
            "actual_reclaimed_blocks": 89,
        },
    }
    actions = [
        {
            "action_id": "action-1",
            "owner_victim_generation_ids": ["lease-base", "lease-fanin"],
        },
        {
            "action_id": "action-1",
            "owner_victim_generation_ids": ["lease-fanin"],
        },
    ]

    result = summary._action_lineage_summary(decision, actions)

    assert result["raw_action_row_count"] == 2
    assert result["unique_action_count"] == 1
    assert result["unique_owner_victim_generation_count"] == 2
    assert result["decision_actual_victim_count"] == 2
    assert result["decision_actual_reclaimed_blocks"] == 89
    assert result["adaptive_extra_critical_lease_ids"] == ["lease-fanin"]
    assert result["adaptive_extra_pruned_branch_lease_ids"] == []
    assert result["adaptive_extra_is_low_value_off_critical"] is False
    assert result["decision_precedes_final_topk"] is False


def test_action_lineage_accepts_only_mapped_pruned_noncritical_extra_victim():
    decision = {
        "target_probe": {
            "adaptive_headroom_extra_lease_ids": ["lease-low"],
            "winner_candidate_lease_ids": ["lease-winner"],
            "fanout_join_candidate_lease_ids": ["lease-fanin"],
            "lease_program_turn": {
                "lease-low": {"program_id": "wf:loser"},
            },
            "pruned_program_ids": ["wf:loser"],
            "decision_precedes_final_topk": True,
        },
        "victim_accounting": {
            "actual_victim_count": 1,
            "actual_reclaimed_blocks": 27,
        },
    }

    result = summary._action_lineage_summary(decision, [])

    assert result["adaptive_extra_program_ids"] == ["wf:loser"]
    assert result["adaptive_extra_critical_lease_ids"] == []
    assert result["adaptive_extra_pruned_branch_lease_ids"] == ["lease-low"]
    assert result["adaptive_extra_is_low_value_off_critical"] is True


def test_diagnosis_rejects_critical_extra_victim_despite_better_end_to_end_metrics():
    adaptive = _diagnosis_cell(
        mean_jct_ms=90,
        p95_jct_ms=110,
        throughput=1.2,
        goodput=1.1,
        computed_tokens=120,
        critical_tokens=70,
        off_critical_tokens=40,
        adaptive_headroom_events=1,
        critical_extra=True,
    )

    result = summary._diagnosis(_diagnosis_cells(adaptive))

    assert (
        result["branch"] == "headroom_treatment_without_low_value_live_victim_contrast"
    )
    assert result["release_budget_inference_eligible"] is False
    assert result["low_value_lineage_contrast"] is False
    assert result["critical_extra_victim"] is True
    assert result["all_required_end_to_end_metrics_improved"] is True
    assert result["aggregate_token_deltas_are_causal_victim_evidence"] is False


def test_diagnosis_requires_throughput_for_release_budget_support():
    adaptive = _diagnosis_cell(
        mean_jct_ms=90,
        p95_jct_ms=110,
        throughput=0.95,
        goodput=1.1,
        computed_tokens=120,
        critical_tokens=60,
        off_critical_tokens=50,
        adaptive_headroom_events=1,
        low_value_extra=True,
    )

    result = summary._diagnosis(_diagnosis_cells(adaptive))

    assert result["release_budget_inference_eligible"] is True
    assert result["all_required_end_to_end_metrics_improved"] is False
    assert result["any_required_end_to_end_metric_improved"] is True
    assert result["branch"] == "mixed_development_signal"


def test_diagnosis_supports_release_budget_with_valid_lineage_and_metrics():
    adaptive = _diagnosis_cell(
        mean_jct_ms=90,
        p95_jct_ms=110,
        throughput=1.2,
        goodput=1.1,
        computed_tokens=120,
        critical_tokens=60,
        off_critical_tokens=50,
        adaptive_headroom_events=1,
        low_value_extra=True,
    )

    result = summary._diagnosis(_diagnosis_cells(adaptive))

    assert result["low_value_lineage_contrast"] is True
    assert result["critical_extra_victim"] is False
    assert result["release_budget_inference_eligible"] is True
    assert result["all_required_end_to_end_metrics_improved"] is True
    assert result["branch"] == "release_budget_missing_mechanism_supported"


def test_diagnosis_does_not_call_current_best_when_its_throughput_is_lower():
    current = _diagnosis_cell(
        mean_jct_ms=80,
        p95_jct_ms=90,
        throughput=0.8,
        goodput=1.2,
    )
    adaptive = _diagnosis_cell(
        mean_jct_ms=100,
        p95_jct_ms=110,
        throughput=1.0,
        goodput=1.0,
        adaptive_headroom_events=1,
        low_value_extra=True,
    )
    continuum = _diagnosis_cell(
        mean_jct_ms=120,
        p95_jct_ms=130,
        throughput=0.9,
        goodput=0.9,
    )

    result = summary._diagnosis(
        {
            summary.CURRENT_ACCL_MODE: current,
            summary.ADAPTIVE_HEADROOM_MODE: adaptive,
            summary.CONTINUUM_MODE: continuum,
        }
    )

    assert result["current_accl_best_across_three_arms"] is False
    assert result["branch"] == "mixed_development_signal"
