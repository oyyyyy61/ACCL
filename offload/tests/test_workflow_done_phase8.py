from offload.core.identity import CacheBlockKey, ExecutionBlockRef
from offload.core.segment_binding import BindingState, ReuseScope, RetentionClass, SegmentBinding, SegmentMeta, SourceType, TaskTier
from offload.core.ttl_lease import LeaseReason, TTLLease
from offload.runtime.workflow_done import WorkflowDoneHandler


def key():
    return CacheBlockKey("h1", None, "model", "tok", None, 16, "fp16")


def segment(segment_id="seg", tier=TaskTier.L0, retention=RetentionClass.CURRENT_WORKFLOW, semantic_dead=False):
    return SegmentMeta(
        segment_id=segment_id,
        semantic_segment_id="semantic",
        program_id="program",
        workflow_id="workflow",
        workflow_epoch=1,
        request_id="req",
        node_id="node",
        source_type=SourceType.SYSTEM_PROMPT,
        reuse_scope=ReuseScope.WORKFLOW_LOCAL,
        token_range=(0, 16),
        task_tier=tier,
        tier_reason="test",
        retention_class=retention,
        semantic_dead=semantic_dead,
    )


def binding():
    ref = ExecutionBlockRef("seq", 0, "req")
    return SegmentBinding("bind", "seg", "semantic", "req", "program", "workflow", 1, [ref], [key()], state=BindingState.RETAINED_CACHE)


def lease():
    return TTLLease("lease", "req", "bind", [key()], "workflow", 1, 1, 1.0, 10.0, LeaseReason.TOOL_WAIT)


def test_workflow_done_closes_bindings_invalidates_leases_and_downgrades_l0():
    meta = segment()
    item = binding()
    protection = lease()
    result = WorkflowDoneHandler().mark_done(
        workflow_id="workflow",
        workflow_epoch=1,
        now_mono=5.0,
        segments=[meta],
        bindings=[item],
        leases=[protection],
    )

    assert result.closed_binding_ids == ("bind",)
    assert result.invalidated_lease_ids == ("lease",)
    assert result.downgraded_segment_ids == ("seg",)
    assert meta.task_tier == TaskTier.NONE
    assert meta.retention_class == RetentionClass.POST_WORKFLOW_COLD
    assert meta.policy_input_version == 1
    assert not item.is_active
    assert not protection.valid


def test_workflow_done_marks_declared_segments_semantic_dead():
    meta = segment("dead", tier=TaskTier.L1)

    result = WorkflowDoneHandler().mark_done(
        workflow_id="workflow",
        workflow_epoch=1,
        now_mono=5.0,
        segments=[meta],
        bindings=[],
        leases=[],
        semantic_dead_segment_ids={"dead"},
    )

    assert result.semantic_dead_segment_ids == ("dead",)
    assert meta.semantic_dead
    assert meta.retention_class == RetentionClass.SEMANTIC_DEAD
    assert meta.task_tier == TaskTier.L1
