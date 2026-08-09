"""Workflow completion handling for v3.4 retention downgrades."""

from __future__ import annotations

from dataclasses import dataclass, field

from offload.core.segment_binding import RetentionClass, SegmentBinding, SegmentMeta, TaskTier
from offload.core.ttl_lease import TTLLease


@dataclass(frozen=True)
class WorkflowDoneResult:
    workflow_id: str
    workflow_epoch: int
    closed_binding_ids: tuple[str, ...] = field(default_factory=tuple)
    invalidated_lease_ids: tuple[str, ...] = field(default_factory=tuple)
    downgraded_segment_ids: tuple[str, ...] = field(default_factory=tuple)
    semantic_dead_segment_ids: tuple[str, ...] = field(default_factory=tuple)


class WorkflowDoneHandler:
    """Closes workflow-owned state and removes active L0 protection."""

    def mark_done(
        self,
        *,
        workflow_id: str,
        workflow_epoch: int,
        now_mono: float,
        segments: list[SegmentMeta],
        bindings: list[SegmentBinding],
        leases: list[TTLLease],
        semantic_dead_segment_ids: set[str] | None = None,
    ) -> WorkflowDoneResult:
        semantic_dead_segment_ids = semantic_dead_segment_ids or set()
        closed: list[str] = []
        for binding in bindings:
            if binding.workflow_id == workflow_id and binding.workflow_epoch == workflow_epoch and binding.is_active:
                binding.close(now_mono)
                closed.append(binding.binding_id)

        invalidated: list[str] = []
        for lease in leases:
            if lease.workflow_id == workflow_id and lease.workflow_epoch == workflow_epoch and lease.valid:
                lease.invalidate(now_mono)
                invalidated.append(lease.lease_id)

        downgraded: list[str] = []
        semantic_dead: list[str] = []
        for segment in segments:
            if segment.workflow_id != workflow_id or segment.workflow_epoch != workflow_epoch:
                continue
            changed = False
            if segment.task_tier == TaskTier.L0:
                segment.task_tier = TaskTier.NONE
                segment.tier_reason = "workflow_done_l0_downgraded"
                changed = True
            if segment.retention_class == RetentionClass.CURRENT_WORKFLOW:
                segment.retention_class = RetentionClass.POST_WORKFLOW_COLD
                changed = True
            if segment.segment_id in semantic_dead_segment_ids or segment.semantic_dead:
                segment.semantic_dead = True
                segment.retention_class = RetentionClass.SEMANTIC_DEAD
                semantic_dead.append(segment.segment_id)
                changed = True
            if changed:
                segment.policy_input_version += 1
                downgraded.append(segment.segment_id)

        return WorkflowDoneResult(
            workflow_id=workflow_id,
            workflow_epoch=workflow_epoch,
            closed_binding_ids=tuple(closed),
            invalidated_lease_ids=tuple(invalidated),
            downgraded_segment_ids=tuple(downgraded),
            semantic_dead_segment_ids=tuple(semantic_dead),
        )
