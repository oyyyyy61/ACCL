from offload.core.block_policy import BlockPolicyResolver, OffloadEligibility
from offload.core.identity import CacheBlockKey, ExecutionBlockRef
from offload.core.segment_binding import (
    BindingState,
    RetentionClass,
    ReuseScope,
    SegmentBinding,
    SegmentMeta,
    SourceType,
    TaskTier,
)
from offload.core.ttl_lease import LeaseReason, TTLLease, TTLLeaseTable


def key(name="h1"):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def binding(binding_id, segment_id, block, state=BindingState.REQUIRED):
    return SegmentBinding(
        binding_id=binding_id,
        segment_id=segment_id,
        semantic_segment_id=segment_id,
        request_id=f"req-{binding_id}",
        program_id="program",
        workflow_id="workflow",
        workflow_epoch=1,
        execution_block_refs=[ExecutionBlockRef(f"seq-{binding_id}", 0, f"req-{binding_id}")],
        cache_block_keys=[block],
        state=state,
    )


def segment(segment_id, version, tier=TaskTier.L2, retention=RetentionClass.CURRENT_WORKFLOW):
    return SegmentMeta(
        segment_id=segment_id,
        semantic_segment_id=segment_id,
        program_id="program",
        workflow_id="workflow",
        workflow_epoch=1,
        request_id="req",
        node_id="node",
        source_type=SourceType.USER_INPUT,
        reuse_scope=ReuseScope.WORKFLOW_LOCAL,
        token_range=(0, 16),
        task_tier=tier,
        tier_reason="test",
        retention_class=retention,
        next_use_lower_bound=100.0,
        next_use_estimate=120.0,
        next_use_confidence=0.8,
        policy_input_version=version,
    )


def test_policy_version_is_stable_when_inputs_do_not_change():
    block = key()
    resolver = BlockPolicyResolver()
    bindings = [binding("a", "seg-a", block)]
    segments = {"seg-a": segment("seg-a", 1)}
    leases = TTLLeaseTable()

    first = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=leases)
    second = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=leases)

    assert first.block_policy_version == 1
    assert second.block_policy_version == 1
    assert second.policy_fingerprint == first.policy_fingerprint


def test_policy_version_increments_when_non_max_segment_version_changes():
    block = key()
    resolver = BlockPolicyResolver()
    bindings = [binding("a", "seg-a", block), binding("b", "seg-b", block)]
    segments = {"seg-a": segment("seg-a", 10), "seg-b": segment("seg-b", 5)}
    leases = TTLLeaseTable()

    first = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=leases)
    segments["seg-b"].policy_input_version = 6
    second = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=leases)

    assert max(item.policy_input_version for item in segments.values()) == 10
    assert second.block_policy_version == first.block_policy_version + 1


def test_policy_version_increments_on_lease_add_and_close():
    block = key()
    resolver = BlockPolicyResolver()
    bindings = [binding("a", "seg-a", block, BindingState.TOOL_WAITING)]
    segments = {"seg-a": segment("seg-a", 1)}
    leases = TTLLeaseTable()

    first = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=leases)
    leases.add(
        TTLLease(
            "lease-a",
            "req-a",
            "bind-a",
            [block],
            "workflow",
            1,
            1,
            1.0,
            10.0,
            LeaseReason.TOOL_WAIT,
        )
    )
    second = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=leases)
    leases.close_owner_request("req-a", 11.0)
    third = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=leases)

    assert second.block_policy_version == first.block_policy_version + 1
    assert third.block_policy_version == second.block_policy_version + 1


def test_block_policy_excludes_old_l0_from_effective_tier():
    block = key()
    resolver = BlockPolicyResolver()
    bindings = [binding("a", "old-l0", block), binding("b", "new-l2", block)]
    segments = {
        "old-l0": segment("old-l0", 1, TaskTier.L0, RetentionClass.POST_WORKFLOW_COLD),
        "new-l2": segment("new-l2", 1, TaskTier.L2, RetentionClass.CURRENT_WORKFLOW),
    }

    policy = resolver.resolve(block, bindings=bindings, segments_by_id=segments, lease_table=TTLLeaseTable())

    assert policy.effective_tier == TaskTier.L2
    assert policy.retention_class == RetentionClass.POST_WORKFLOW_COLD
    assert policy.offload_eligibility == OffloadEligibility.NOT_ELIGIBLE
