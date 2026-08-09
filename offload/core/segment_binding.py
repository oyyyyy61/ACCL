"""v3.4 SegmentMeta and request-local SegmentBinding lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from offload.core.identity import CacheBlockKey, ExecutionBlockRef


class TaskTier(str, Enum):
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    NONE = "NONE"


class SourceType(str, Enum):
    SYSTEM_PROMPT = "SYSTEM_PROMPT"
    TOOL_SCHEMA = "TOOL_SCHEMA"
    WORKFLOW_DESCRIPTION = "WORKFLOW_DESCRIPTION"
    USER_INPUT = "USER_INPUT"
    ASSISTANT_HISTORY = "ASSISTANT_HISTORY"
    TOOL_RESULT = "TOOL_RESULT"
    BRANCH_LOCAL_CONTEXT = "BRANCH_LOCAL_CONTEXT"
    ACTIVE_TAIL = "ACTIVE_TAIL"


class ReuseScope(str, Enum):
    REQUEST_LOCAL = "REQUEST_LOCAL"
    WORKFLOW_LOCAL = "WORKFLOW_LOCAL"
    WORKFLOW_SHARED = "WORKFLOW_SHARED"
    GLOBAL_CANDIDATE = "GLOBAL_CANDIDATE"


class RetentionClass(str, Enum):
    CURRENT_WORKFLOW = "CURRENT_WORKFLOW"
    GLOBAL_CACHE = "GLOBAL_CACHE"
    POST_WORKFLOW_COLD = "POST_WORKFLOW_COLD"
    SEMANTIC_DEAD = "SEMANTIC_DEAD"
    CACHE_EVICTABLE = "CACHE_EVICTABLE"


class BindingState(str, Enum):
    REQUIRED = "REQUIRED"
    TOOL_WAITING = "TOOL_WAITING"
    RETAINED_CACHE = "RETAINED_CACHE"
    CLOSED = "CLOSED"


TIER_RANK = {
    TaskTier.NONE: 0,
    TaskTier.L2: 1,
    TaskTier.L1: 2,
    TaskTier.L0: 3,
}


RETENTION_PRIORITY = {
    RetentionClass.CURRENT_WORKFLOW: 0,
    RetentionClass.GLOBAL_CACHE: 1,
    RetentionClass.POST_WORKFLOW_COLD: 2,
    RetentionClass.CACHE_EVICTABLE: 3,
    RetentionClass.SEMANTIC_DEAD: 4,
}


@dataclass
class SegmentMeta:
    """Application-level segment semantics without residency fields."""

    segment_id: str
    semantic_segment_id: str
    program_id: str
    workflow_id: str
    workflow_epoch: int
    request_id: str
    node_id: str
    source_type: SourceType
    reuse_scope: ReuseScope
    token_range: tuple[int, int]
    task_tier: TaskTier
    tier_reason: str
    retention_class: RetentionClass = RetentionClass.CURRENT_WORKFLOW
    next_use_lower_bound: float | None = None
    next_use_estimate: float | None = None
    next_use_confidence: float = 0.0
    has_unknown_next_use: bool = False
    semantic_dead: bool = False
    policy_input_version: int = 0

    def __post_init__(self) -> None:
        start, end = self.token_range
        if start < 0 or end < start:
            raise ValueError("token_range must be [start, end) with start >= 0")
        if not 0.0 <= self.next_use_confidence <= 1.0:
            raise ValueError("next_use_confidence must be in [0, 1]")


@dataclass
class SegmentBinding:
    """Request-local binding from one segment instance to cache blocks."""

    binding_id: str
    segment_id: str
    semantic_segment_id: str
    request_id: str
    program_id: str
    workflow_id: str
    workflow_epoch: int
    execution_block_refs: list[ExecutionBlockRef]
    cache_block_keys: list[CacheBlockKey]
    state: BindingState = BindingState.REQUIRED
    created_at_mono: float = 0.0
    closed_at_mono: float | None = None
    _history: list[BindingState] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.binding_id:
            raise ValueError("binding_id is required")
        if not self.cache_block_keys:
            raise ValueError("SegmentBinding requires at least one CacheBlockKey")
        self._history.append(self.state)

    @property
    def is_active(self) -> bool:
        return self.state in {
            BindingState.REQUIRED,
            BindingState.TOOL_WAITING,
            BindingState.RETAINED_CACHE,
        }

    @property
    def history(self) -> tuple[BindingState, ...]:
        return tuple(self._history)

    def mark_required(self) -> None:
        if self.state == BindingState.CLOSED:
            raise RuntimeError("closed binding cannot become required")
        self._transition(BindingState.REQUIRED)

    def mark_tool_waiting(self) -> None:
        if self.state != BindingState.REQUIRED:
            raise RuntimeError("TOOL_WAITING requires REQUIRED state")
        self._transition(BindingState.TOOL_WAITING)

    def mark_retained_cache(self) -> None:
        if self.state == BindingState.CLOSED:
            raise RuntimeError("closed binding cannot be retained")
        self._transition(BindingState.RETAINED_CACHE)

    def close(self, closed_at_mono: float) -> None:
        if self.state == BindingState.CLOSED:
            return
        self.closed_at_mono = closed_at_mono
        self._transition(BindingState.CLOSED)

    def _transition(self, next_state: BindingState) -> None:
        self.state = next_state
        self._history.append(next_state)


def highest_current_workflow_tier(segments: list[SegmentMeta]) -> TaskTier:
    current = [
        segment.task_tier
        for segment in segments
        if segment.retention_class == RetentionClass.CURRENT_WORKFLOW
    ]
    if not current:
        return TaskTier.NONE
    return max(current, key=lambda tier: TIER_RANK[tier])


def strongest_retention_class(segments: list[SegmentMeta]) -> RetentionClass:
    if not segments:
        return RetentionClass.CACHE_EVICTABLE
    return max(
        segments,
        key=lambda segment: RETENTION_PRIORITY[segment.retention_class],
    ).retention_class
