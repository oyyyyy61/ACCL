"""v3.4 action intent, ACK, and completion protocol objects."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from offload.core.identity import CacheBlockKey, ExecutionBlockRef


class ActionType(str, Enum):
    OFFLOAD_D2H = "OFFLOAD_D2H"
    RESTORE_H2D = "RESTORE_H2D"
    DROP_GPU_COPY = "DROP_GPU_COPY"
    DROP_CPU_COPY = "DROP_CPU_COPY"
    FINAL_RECLAIM = "FINAL_RECLAIM"
    CANCEL_ACTION = "CANCEL_ACTION"
    REBUILD_BY_PREFILL = "REBUILD_BY_PREFILL"


class ActionPriority(str, Enum):
    REQUIRED_NOW_H2D = "REQUIRED_NOW_H2D"
    DEADLINE_PREFETCH_H2D = "DEADLINE_PREFETCH_H2D"
    ORDINARY_PREFETCH_H2D = "ORDINARY_PREFETCH_H2D"
    SEMANTIC_DEAD_RECLAIM = "SEMANTIC_DEAD_RECLAIM"
    CACHE_EVICTABLE_D2H = "CACHE_EVICTABLE_D2H"
    L2_D2H = "L2_D2H"
    L1_D2H = "L1_D2H"


class ActionAckStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    DEFERRED = "DEFERRED"
    REJECTED = "REJECTED"
    DUPLICATE = "DUPLICATE"
    STALE = "STALE"


class ActionCompletionStatus(str, Enum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    POLICY_STALE = "POLICY_STALE"
    DATA_STALE = "DATA_STALE"
    ALLOCATION_STALE = "ALLOCATION_STALE"


@dataclass(frozen=True)
class ActionIntent:
    intent_id: str
    idempotency_key: str
    attempt: int
    action: ActionType
    cache_block_key: CacheBlockKey
    expected_block_policy_version: int
    expected_location_version: int
    expected_content_version: int
    priority: ActionPriority
    deadline_mono: float | None
    reason_code: str
    created_at_mono: float
    expires_at_mono: float
    event_id: str | None = None
    execution_block_refs: tuple[ExecutionBlockRef, ...] = ()

    def __post_init__(self) -> None:
        if self.attempt < 1:
            raise ValueError("attempt must start at 1")
        if self.expires_at_mono < self.created_at_mono:
            raise ValueError("expires_at_mono must not be earlier than created_at_mono")
        if len(set(self.execution_block_refs)) != len(self.execution_block_refs):
            raise ValueError("execution_block_refs must be unique")
        if self.action != ActionType.RESTORE_H2D and self.execution_block_refs:
            raise ValueError("execution_block_refs are valid only for RESTORE_H2D")

    @property
    def effective_event_id(self) -> str:
        return self.event_id or f"intent:{self.intent_id}:{self.attempt}"


@dataclass(frozen=True)
class ActionAck:
    intent_id: str
    action: ActionType
    status: ActionAckStatus
    reason: str
    previous_result: str | None = None
    event_id: str | None = None
    created_at_mono: float | None = None


@dataclass(frozen=True)
class ActionCompletion:
    intent_id: str
    task_id: str
    status: ActionCompletionStatus
    cache_block_key: CacheBlockKey
    location_version_after: int | None
    error: str | None = None
    event_id: str | None = None
    created_at_mono: float | None = None
