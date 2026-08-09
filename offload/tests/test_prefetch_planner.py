from dataclasses import replace

from offload.core.action_intent import ActionPriority, ActionType
from offload.core.block_policy import BlockPolicy, OffloadEligibility, ReclaimClass, RestorePriority
from offload.core.identity import CacheBlockKey
from offload.runtime.metrics_v34 import V34Metrics
from offload.core.policy_engine_v34 import PolicyEngineConfig
from offload.runtime.prefetch import PrefetchPlanner
from offload.runtime.residency import BlockResidencyRecord, ResidencyState
from offload.core.segment_binding import RetentionClass, TaskTier


def key(name="h1"):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def policy(**overrides):
    base = BlockPolicy(
        cache_block_key=key(),
        block_policy_version=1,
        policy_fingerprint="fp",
        active_binding_count=1,
        active_owner_count=1,
        required_now=False,
        effective_tier=TaskTier.L1,
        retention_class=RetentionClass.CURRENT_WORKFLOW,
        has_active_lease=False,
        effective_deadline_mono=None,
        next_use_lower_bound=10.0,
        next_use_estimate=9.0,
        has_unknown_next_use=False,
        aggregated_next_use_confidence=1.0,
        offload_eligibility=OffloadEligibility.NOT_ELIGIBLE,
        restore_priority=RestorePriority.PREFETCH,
        reclaim_class=ReclaimClass.NONE,
    )
    return replace(base, **overrides)


def residency(state=ResidencyState.CPU_ONLY):
    return BlockResidencyRecord(cache_block_key=key(), state=state, cpu_copy_valid=True, content_version=1, location_version=1)


def test_prefetch_deadline_uses_lower_bound_minus_safety_margin():
    planner = PrefetchPlanner(config=PolicyEngineConfig(safety_margin_seconds=1.5, prefetch_window_seconds=2.0))

    decision = planner.plan(policy(), residency(), now_mono=7.0)

    assert decision.deadline_mono == 8.5
    assert decision.intent is not None
    assert decision.intent.action == ActionType.RESTORE_H2D
    assert decision.intent.priority == ActionPriority.DEADLINE_PREFETCH_H2D
    assert decision.intent.deadline_mono == 8.5


def test_prefetch_late_count_is_observable():
    metrics = V34Metrics()
    planner = PrefetchPlanner(config=PolicyEngineConfig(safety_margin_seconds=1.0, prefetch_window_seconds=3.0), metrics=metrics)

    decision = planner.plan(policy(next_use_lower_bound=5.0), residency(), now_mono=4.5)

    assert decision.late
    assert metrics.late_prefetch_count == 1
    assert metrics.snapshot()["late_prefetch_count"] == 1


def test_unknown_next_use_does_not_emit_deadline_prefetch():
    planner = PrefetchPlanner(config=PolicyEngineConfig(safety_margin_seconds=1.0, prefetch_window_seconds=10.0))

    decision = planner.plan(policy(has_unknown_next_use=True), residency(), now_mono=8.0)

    assert decision.intent is None
    assert decision.reason == "unknown_next_use_requires_policy_pressure_path"


def test_no_known_lower_bound_has_no_prefetch_deadline():
    planner = PrefetchPlanner()

    decision = planner.plan(policy(next_use_lower_bound=None, next_use_estimate=None), residency(), now_mono=1.0)

    assert decision.intent is None
    assert decision.deadline_mono is None
    assert decision.reason == "no_known_next_use_lower_bound"
