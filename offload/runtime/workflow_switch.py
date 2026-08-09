"""Workflow switch reclassification for application-layer segment metadata."""

from __future__ import annotations

from dataclasses import dataclass

from offload.core.schema import CacheClass, ProgramState, ReuseScope, SegmentMeta, WorkflowPhase
from offload.core.types import SegmentType


@dataclass(frozen=True)
class WorkflowSwitchResult:
    old_program_id: str
    new_program_state: ProgramState
    segments: list[SegmentMeta]
    reclassified: dict[str, CacheClass]


@dataclass(frozen=True)
class WorkflowSwitchConfig:
    hot_fanout_threshold: int = 3
    keep_recent_access_threshold: int = 2


class WorkflowSwitchEvaluator:
    """Reclassifies old workflow segments when execution switches programs."""

    def __init__(self, config: WorkflowSwitchConfig | None = None) -> None:
        self.config = config or WorkflowSwitchConfig()

    def evaluate(
        self,
        old_program_state: ProgramState,
        segments: list[SegmentMeta],
        *,
        new_program_id: str,
        new_l0_hashes: set[str] | None = None,
        successors: dict[str, tuple[str, ...] | list[str]] | None = None,
    ) -> WorkflowSwitchResult:
        hashes = set(new_l0_hashes or set())
        old_program_state.workflow_phase = WorkflowPhase.SWITCHING
        new_state = ProgramState(
            program_id=new_program_id,
            workflow_phase=WorkflowPhase.ACTIVE,
            successors={
                node_id: tuple(node_successors)
                for node_id, node_successors in (successors or {}).items()
            },
            current_l0_hashes=hashes,
        )
        reclassified: dict[str, CacheClass] = {}
        for segment in segments:
            segment.workflow_active = False
            segment.recently_active = False
            if segment.content_hash in hashes or segment.reuse_scope == ReuseScope.GLOBAL:
                segment.cache_class = CacheClass.GLOBAL_CACHE
                segment.reclaimable = False
            elif self._should_keep_cold(segment):
                segment.cache_class = CacheClass.POST_WORKFLOW_COLD
                segment.reclaimable = False
            else:
                segment.cache_class = CacheClass.RECLAIMABLE
                segment.reclaimable = True
            reclassified[segment.segment_id] = segment.cache_class
        return WorkflowSwitchResult(
            old_program_id=old_program_state.program_id,
            new_program_state=new_state,
            segments=segments,
            reclassified=reclassified,
        )

    def _should_keep_cold(self, segment: SegmentMeta) -> bool:
        if segment.task_tier == SegmentType.L2_DEAD:
            return False
        if segment.reuse_scope == ReuseScope.BRANCH_LOCAL:
            return False
        return (
            segment.fanout >= self.config.hot_fanout_threshold
            or segment.recent_access_count >= self.config.keep_recent_access_threshold
            or segment.must_restore
        )
