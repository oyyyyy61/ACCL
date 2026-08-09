from offload.core.action_intent import ActionType
from offload.core.block_policy import (
    BlockPolicy,
    OffloadEligibility,
    ReclaimClass,
    RestorePriority,
)
from offload.core.identity import CacheBlockKey
from offload.core.policy_engine_v34 import PolicyEngine
from offload.runtime.residency import BlockResidencyRecord, ResidencyState
from offload.core.segment_binding import RetentionClass, TaskTier


def key():
    return CacheBlockKey("h1", None, "model", "tok", None, 16, "fp16")


def policy(required_now=True):
    block = key()
    return BlockPolicy(
        cache_block_key=block,
        block_policy_version=7,
        policy_fingerprint="fp",
        active_binding_count=1,
        active_owner_count=1,
        required_now=required_now,
        effective_tier=TaskTier.L1,
        retention_class=RetentionClass.CURRENT_WORKFLOW,
        has_active_lease=False,
        effective_deadline_mono=None,
        next_use_lower_bound=None,
        next_use_estimate=None,
        has_unknown_next_use=False,
        aggregated_next_use_confidence=0.0,
        offload_eligibility=OffloadEligibility.NOT_ELIGIBLE,
        restore_priority=RestorePriority.REQUIRED_NOW if required_now else RestorePriority.NONE,
        reclaim_class=ReclaimClass.NONE,
    )


def record(state):
    return BlockResidencyRecord(
        cache_block_key=key(),
        state=state,
        content_version=3,
        location_version=5,
    )


def test_required_now_cpu_only_emits_restore_h2d():
    intent = PolicyEngine().decide_required_now(
        policy(),
        record(ResidencyState.CPU_ONLY),
        now_mono=100.0,
    )[0]

    assert intent.action == ActionType.RESTORE_H2D
    assert intent.expected_block_policy_version == 7
    assert intent.expected_location_version == 5
    assert intent.expected_content_version == 3
    assert intent.deadline_mono == 100.0


def test_required_now_freed_emits_rebuild_by_prefill():
    intent = PolicyEngine().decide_required_now(
        policy(),
        record(ResidencyState.FREED),
        now_mono=100.0,
    )[0]

    assert intent.action == ActionType.REBUILD_BY_PREFILL
    assert intent.reason_code == "required_now_freed_rebuild"


def test_required_now_d2h_copying_emits_cancel_action():
    intent = PolicyEngine().decide_required_now(
        policy(),
        record(ResidencyState.D2H_COPYING),
        now_mono=100.0,
    )[0]

    assert intent.action == ActionType.CANCEL_ACTION
    assert "cancel" in intent.reason_code


def test_required_now_gpu_ready_states_emit_no_action():
    engine = PolicyEngine()

    assert engine.decide_required_now(policy(), record(ResidencyState.GPU_ONLY), now_mono=1.0) == []
    assert engine.decide_required_now(policy(), record(ResidencyState.GPU_AND_CPU), now_mono=1.0) == []
    assert engine.decide_required_now(policy(), record(ResidencyState.H2D_COPYING), now_mono=1.0) == []


def test_non_required_policy_emits_no_keep_or_reclaimable_intent():
    intents = PolicyEngine().decide_required_now(
        policy(required_now=False),
        record(ResidencyState.CPU_ONLY),
        now_mono=100.0,
    )

    assert intents == []
