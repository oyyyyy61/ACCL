from argparse import Namespace

from offload.benchmarks.dag_policy.config import PREFETCH_COVERAGE_PHASE
from offload.benchmarks.dag_policy.phase_runner import phase_evidence_metadata
from offload.benchmarks.dag_policy.runner import (
    strict_prefetch_coverage_phase_spec,
)


def test_strict_prefetch_coverage_phase_uses_unfiltered_cpu_store() -> None:
    args = Namespace(lifecycle_accounting=True, kv_offloading_size=1.0)

    assert strict_prefetch_coverage_phase_spec(
        args,
    ) == (
        PREFETCH_COVERAGE_PHASE,
        True,
        False,
        0,
        None,
        True,
        "none",
    )


def test_prefetch_coverage_phase_is_absent_without_strict_cpu_offload() -> None:
    assert (
        strict_prefetch_coverage_phase_spec(
            Namespace(lifecycle_accounting=False, kv_offloading_size=1.0),
        )
        is None
    )


def test_prefetch_coverage_phase_is_excluded_from_performance_claims() -> None:
    assert phase_evidence_metadata(PREFETCH_COVERAGE_PHASE) == {
        "evidence_scope": "lifecycle_action_coverage_only",
        "performance_claim_eligible": False,
    }
    assert phase_evidence_metadata("baseline_vllm") == {
        "evidence_scope": "performance_evaluation",
        "performance_claim_eligible": True,
    }
    assert (
        strict_prefetch_coverage_phase_spec(
            Namespace(lifecycle_accounting=True, kv_offloading_size=0.0),
        )
        is None
    )
