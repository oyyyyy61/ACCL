"""Runtime exception handling helpers for v3.4 static execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from offload.runtime.metrics_v34 import V34Metrics
from offload.runtime.replay_log import ReplayLog
from offload.core.segment_binding import SegmentBinding
from offload.core.ttl_lease import TTLLease
from offload.runtime.v34_runtime_adapter import V34RuntimeAdapter


class RuntimeEventType(str, Enum):
    REQUEST_CANCELLED = "request_cancelled"
    REQUEST_FAILED = "request_failed"
    TOOL_TIMEOUT = "tool_timeout"
    TOOL_FAILED = "tool_failed"
    WORKFLOW_ABORTED = "workflow_aborted"
    SEQUENCE_RELEASED = "sequence_released"
    ENGINE_SHUTDOWN = "engine_shutdown"
    COPY_FAILED = "copy_failed"
    COPY_TIMEOUT = "copy_timeout"
    EXECUTION_BLOCK_TABLE_COMMIT_FAILED = "execution_block_table_commit_failed"


@dataclass(frozen=True)
class RuntimeExceptionResult:
    event_type: RuntimeEventType
    closed_binding_ids: tuple[str, ...] = field(default_factory=tuple)
    invalidated_lease_ids: tuple[str, ...] = field(default_factory=tuple)
    cancelled_intent_ids: tuple[str, ...] = field(default_factory=tuple)
    failed_intent_ids: tuple[str, ...] = field(default_factory=tuple)


class RuntimeExceptionHandler:
    """Applies the Phase 5 cleanup contract around abnormal runtime events."""

    def __init__(self, *, adapter: V34RuntimeAdapter | None = None, replay_log: ReplayLog | None = None, metrics: V34Metrics | None = None) -> None:
        self.adapter = adapter
        self.replay_log = replay_log
        self.metrics = metrics

    def handle(
        self,
        event_type: RuntimeEventType,
        *,
        now_mono: float,
        bindings: Iterable[SegmentBinding] = (),
        leases: Iterable[TTLLease] = (),
        cancel_intent_ids: Iterable[str] = (),
        fail_intent_ids: Iterable[str] = (),
    ) -> RuntimeExceptionResult:
        closed_binding_ids = []
        for binding in bindings:
            if binding.is_active:
                binding.close(now_mono)
                closed_binding_ids.append(binding.binding_id)

        invalidated_lease_ids = []
        for lease in leases:
            if lease.valid:
                lease.invalidate(now_mono)
                invalidated_lease_ids.append(lease.lease_id)

        cancelled_intent_ids = []
        if self.adapter is not None:
            for intent_id in cancel_intent_ids:
                self.adapter.cancel(intent_id, now_mono=now_mono, reason=event_type.value)
                cancelled_intent_ids.append(intent_id)

        failed_intent_ids = []
        if self.adapter is not None:
            for intent_id in fail_intent_ids:
                self.adapter.fail(intent_id, now_mono=now_mono, reason=event_type.value)
                failed_intent_ids.append(intent_id)

        if self.metrics is not None and (cancelled_intent_ids or failed_intent_ids):
            self.metrics.record_stale_applied()

        result = RuntimeExceptionResult(
            event_type=event_type,
            closed_binding_ids=tuple(closed_binding_ids),
            invalidated_lease_ids=tuple(invalidated_lease_ids),
            cancelled_intent_ids=tuple(cancelled_intent_ids),
            failed_intent_ids=tuple(failed_intent_ids),
        )
        if self.replay_log is not None:
            self.replay_log.append(
                "runtime_exception",
                created_at_mono=now_mono,
                payload={
                    "event_type": event_type.value,
                    "closed_binding_ids": list(result.closed_binding_ids),
                    "invalidated_lease_ids": list(result.invalidated_lease_ids),
                    "cancelled_intent_ids": list(result.cancelled_intent_ids),
                    "failed_intent_ids": list(result.failed_intent_ids),
                },
            )
        return result
