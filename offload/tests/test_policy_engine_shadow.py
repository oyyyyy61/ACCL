from offload.core.action_intent import ActionType
from offload.core.block_policy import BlockPolicy, OffloadEligibility, ReclaimClass, RestorePriority
from offload.core.identity import CacheBlockKey
from offload.core.policy_engine_v34 import (
    CopyQueueSnapshot,
    PolicyEngine,
    PolicyEngineConfig,
    PressureLevel,
    PressureSnapshot,
)
from offload.runtime.residency import BlockResidencyRecord, ResidencyState
from offload.core.segment_binding import RetentionClass, TaskTier


def key(name="h1"):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def policy(**overrides):
    data = dict(
        cache_block_key=key(),
        block_policy_version=1,
        policy_fingerprint="fp",
        active_binding_count=1,
        active_owner_count=1,
        required_now=False,
        effective_tier=TaskTier.L2,
        retention_class=RetentionClass.CURRENT_WORKFLOW,
        has_active_lease=False,
        effective_deadline_mono=None,
        next_use_lower_bound=100.0,
        next_use_estimate=110.0,
        has_unknown_next_use=False,
        aggregated_next_use_confidence=0.8,
        offload_eligibility=OffloadEligibility.ELIGIBLE_HIGH,
        restore_priority=RestorePriority.PREFETCH,
        reclaim_class=ReclaimClass.NONE,
    )
    data.update(overrides)
    return BlockPolicy(**data)


def record(state=ResidencyState.GPU_ONLY, *, active_bindings=1):
    return BlockResidencyRecord(
        cache_block_key=key(),
        state=state,
        gpu_copy_valid=state in {ResidencyState.GPU_ONLY, ResidencyState.GPU_AND_CPU},
        cpu_copy_valid=state in {ResidencyState.CPU_ONLY, ResidencyState.GPU_AND_CPU},
        execution_mapping_ready=state in {ResidencyState.GPU_ONLY, ResidencyState.GPU_AND_CPU},
        content_version=1,
        location_version=1,
    )


def test_active_lease_protects_before_deadline():
    engine = PolicyEngine()
    intents = engine.decide(
        policy(has_active_lease=True, effective_deadline_mono=50.0),
        record(),
        now_mono=10.0,
        pressure=PressureSnapshot(gpu=PressureLevel.CRITICAL),
    )

    assert intents == []


def test_unknown_next_use_l2_offloads_only_under_mid_pressure():
    engine = PolicyEngine()
    low = engine.decide(
        policy(has_unknown_next_use=True, next_use_lower_bound=None),
        record(),
        now_mono=10.0,
        pressure=PressureSnapshot(gpu=PressureLevel.LOW),
    )
    mid = engine.decide(
        policy(has_unknown_next_use=True, next_use_lower_bound=None),
        record(),
        now_mono=10.0,
        pressure=PressureSnapshot(gpu=PressureLevel.MID),
    )

    assert low == []
    assert mid[0].action == ActionType.OFFLOAD_D2H


def test_offload_window_blocks_near_next_use():
    engine = PolicyEngine(PolicyEngineConfig(safety_margin_seconds=1.0))
    intents = engine.decide(
        policy(next_use_lower_bound=11.0),
        record(),
        now_mono=10.0,
        pressure=PressureSnapshot(gpu=PressureLevel.HIGH),
        copy_queue=CopyQueueSnapshot(estimated_d2h_seconds=0.5, estimated_h2d_seconds=0.5),
    )

    assert intents == []


def test_prefetch_deadline_emits_h2d_for_cpu_only_block():
    engine = PolicyEngine(PolicyEngineConfig(safety_margin_seconds=1.0, prefetch_window_seconds=5.0))
    intent = engine.decide(
        policy(next_use_lower_bound=100.0),
        record(ResidencyState.CPU_ONLY),
        now_mono=95.0,
    )[0]

    assert intent.action == ActionType.RESTORE_H2D
    assert intent.reason_code == "prefetch_deadline_approaching"
    assert intent.deadline_mono == 99.0


def test_cache_evictable_duplicate_cleanup_and_final_reclaim():
    engine = PolicyEngine()
    drop = engine.decide(
        policy(retention_class=RetentionClass.CACHE_EVICTABLE, active_binding_count=0),
        record(ResidencyState.GPU_AND_CPU),
        now_mono=1.0,
        pressure=PressureSnapshot(gpu=PressureLevel.HIGH),
    )[0]
    reclaim = engine.decide(
        policy(retention_class=RetentionClass.CACHE_EVICTABLE, active_binding_count=0),
        record(ResidencyState.CPU_ONLY),
        now_mono=1.0,
        pressure=PressureSnapshot(gpu=PressureLevel.HIGH, cpu=PressureLevel.HIGH),
    )[0]

    assert drop.action == ActionType.DROP_GPU_COPY
    assert reclaim.action == ActionType.FINAL_RECLAIM


def test_semantic_dead_reclaims_without_d2h():
    intent = PolicyEngine().decide(
        policy(retention_class=RetentionClass.SEMANTIC_DEAD, active_binding_count=0),
        record(ResidencyState.GPU_ONLY),
        now_mono=1.0,
    )[0]

    assert intent.action == ActionType.FINAL_RECLAIM
