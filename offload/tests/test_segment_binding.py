import pytest

from offload.core.identity import CacheBlockKey, ExecutionBlockRef
from offload.core.segment_binding import (
    BindingState,
    RetentionClass,
    ReuseScope,
    SegmentBinding,
    SegmentMeta,
    SourceType,
    TaskTier,
    highest_current_workflow_tier,
)


def key(name):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def ref(request_id="req-1", index=0):
    return ExecutionBlockRef(f"seq-{request_id}", index, request_id)


def binding(binding_id="bind-1", request_id="req-1", cache_key=None):
    return SegmentBinding(
        binding_id=binding_id,
        segment_id=f"seg-{binding_id}",
        semantic_segment_id="semantic-shared",
        request_id=request_id,
        program_id="program",
        workflow_id="workflow",
        workflow_epoch=1,
        execution_block_refs=[ref(request_id)],
        cache_block_keys=[cache_key or key("h1")],
        created_at_mono=1.0,
    )


def segment(segment_id, tier, retention=RetentionClass.CURRENT_WORKFLOW):
    return SegmentMeta(
        segment_id=segment_id,
        semantic_segment_id="semantic-shared",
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
    )


def test_segment_binding_lifecycle_closes_and_becomes_inactive():
    item = binding()

    assert item.state == BindingState.REQUIRED
    assert item.is_active
    item.mark_tool_waiting()
    item.mark_retained_cache()
    item.close(9.0)

    assert item.state == BindingState.CLOSED
    assert item.closed_at_mono == 9.0
    assert not item.is_active
    assert item.history == (
        BindingState.REQUIRED,
        BindingState.TOOL_WAITING,
        BindingState.RETAINED_CACHE,
        BindingState.CLOSED,
    )


def test_closed_binding_cannot_reopen():
    item = binding()
    item.close(3.0)

    with pytest.raises(RuntimeError):
        item.mark_required()


def test_same_semantic_segment_can_bind_different_cache_keys_independently():
    first = binding("bind-a", "req-a", key("hash-a"))
    second = binding("bind-b", "req-b", key("hash-b"))

    assert first.semantic_segment_id == second.semantic_segment_id
    assert first.cache_block_keys != second.cache_block_keys
    first.close(4.0)
    assert not first.is_active
    assert second.is_active


def test_old_l0_retention_is_history_only_for_effective_tier():
    old_l0 = segment("old", TaskTier.L0, RetentionClass.POST_WORKFLOW_COLD)
    current_l2 = segment("new", TaskTier.L2, RetentionClass.CURRENT_WORKFLOW)

    assert highest_current_workflow_tier([old_l0, current_l2]) == TaskTier.L2
