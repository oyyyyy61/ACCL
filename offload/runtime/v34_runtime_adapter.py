"""Adapter from v3.4 ActionIntent to the static residency runtime."""

from __future__ import annotations

from offload.core.action_intent import (
    ActionAck,
    ActionAckStatus,
    ActionCompletion,
    ActionCompletionStatus,
    ActionIntent,
    ActionType,
)
from offload.runtime.replay_log import ReplayLog
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.transfer_task import (
    TransferDirection,
    TransferStatus,
    TransferTask,
)

_STATUS_MAP = {
    TransferStatus.COMPLETED: ActionCompletionStatus.COMPLETED,
    TransferStatus.FAILED: ActionCompletionStatus.FAILED,
    TransferStatus.CANCELLED: ActionCompletionStatus.CANCELLED,
    TransferStatus.POLICY_STALE: ActionCompletionStatus.POLICY_STALE,
    TransferStatus.DATA_STALE: ActionCompletionStatus.DATA_STALE,
    TransferStatus.ALLOCATION_STALE: ActionCompletionStatus.ALLOCATION_STALE,
}


class V34RuntimeAdapter:
    """Idempotent boundary for ActionIntent submission and completion."""

    def __init__(
        self,
        residency_table: StaticResidencyTable,
        *,
        replay_log: ReplayLog | None = None,
    ) -> None:
        self.residency_table = residency_table
        self.replay_log = replay_log
        self._acks: dict[str, ActionAck] = {}
        self._ack_intent_by_idempotency_key: dict[str, str] = {}
        self._completions: dict[str, ActionCompletion] = {}
        self._tasks_by_intent: dict[str, TransferTask] = {}

    def task_for_intent(self, intent_id: str) -> TransferTask:
        return self._tasks_by_intent[intent_id]

    def submit(self, intent: ActionIntent, *, now_mono: float) -> ActionAck:
        duplicate_ack = self._duplicate_ack(intent, now_mono)
        if duplicate_ack is not None:
            return duplicate_ack
        try:
            if intent.action == ActionType.OFFLOAD_D2H:
                task = self.residency_table.start_d2h(
                    intent_id=intent.intent_id,
                    cache_block_key=intent.cache_block_key,
                    expected_block_policy_version=intent.expected_block_policy_version,
                    now_mono=now_mono,
                )
                self._tasks_by_intent[intent.intent_id] = task
                ack = self._ack(
                    intent, ActionAckStatus.ACCEPTED, task.task_id, now_mono
                )
            elif intent.action == ActionType.RESTORE_H2D:
                if (
                    self.residency_table.execution_table is not None
                    and not intent.execution_block_refs
                ):
                    raise RuntimeError(
                        "RESTORE_H2D requires execution_block_refs when an "
                        "execution table is active"
                    )
                task = self.residency_table.start_h2d(
                    intent_id=intent.intent_id,
                    cache_block_key=intent.cache_block_key,
                    expected_block_policy_version=intent.expected_block_policy_version,
                    now_mono=now_mono,
                    execution_block_refs=intent.execution_block_refs,
                )
                self._tasks_by_intent[intent.intent_id] = task
                ack = self._ack(
                    intent, ActionAckStatus.ACCEPTED, task.task_id, now_mono
                )
            elif intent.action == ActionType.DROP_GPU_COPY:
                self.residency_table.drop_gpu_copy(intent.cache_block_key)
                ack = self._ack(
                    intent, ActionAckStatus.ACCEPTED, "gpu copy dropped", now_mono
                )
            elif intent.action == ActionType.FINAL_RECLAIM:
                self.residency_table.final_reclaim(intent.cache_block_key)
                ack = self._ack(
                    intent, ActionAckStatus.ACCEPTED, "final reclaimed", now_mono
                )
            else:
                ack = self._ack(
                    intent,
                    ActionAckStatus.DEFERRED,
                    "action has no static runtime path",
                    now_mono,
                )
        except Exception as exc:
            ack = self._ack(intent, ActionAckStatus.REJECTED, str(exc), now_mono)
        self._acks[intent.intent_id] = ack
        self._ack_intent_by_idempotency_key[intent.idempotency_key] = intent.intent_id
        self._append_ack(ack)
        return ack

    def complete(
        self,
        intent_id: str,
        *,
        commit_execution_mapping: bool = True,
        current_block_policy_version: int | None = None,
        now_mono: float | None = None,
    ) -> ActionCompletion:
        if intent_id in self._completions:
            return self._completions[intent_id]
        task = self._tasks_by_intent[intent_id]
        if task.direction == TransferDirection.D2H:
            completed = self.residency_table.complete_d2h(
                task.task_id, current_block_policy_version=current_block_policy_version
            )
        else:
            completed = self.residency_table.complete_h2d(
                task.task_id,
                commit_execution_mapping=commit_execution_mapping,
                current_block_policy_version=current_block_policy_version,
            )
        result = self._completion_from_task(intent_id, completed, now_mono=now_mono)
        self._completions[intent_id] = result
        self._append_completion(result)
        return result

    def cancel(
        self, intent_id: str, *, now_mono: float, reason: str = "cancelled"
    ) -> ActionCompletion:
        if intent_id in self._completions:
            return self._completions[intent_id]
        task = self._tasks_by_intent[intent_id]
        completed = self.residency_table.cancel_transfer(
            task.task_id, status=TransferStatus.CANCELLED
        )
        result = self._completion_from_task(
            intent_id, completed, now_mono=now_mono, error=reason
        )
        self._completions[intent_id] = result
        self._append_completion(result)
        return result

    def fail(
        self, intent_id: str, *, now_mono: float, reason: str = "failed"
    ) -> ActionCompletion:
        if intent_id in self._completions:
            return self._completions[intent_id]
        task = self._tasks_by_intent[intent_id]
        completed = self.residency_table.fail_transfer(task.task_id)
        result = self._completion_from_task(
            intent_id, completed, now_mono=now_mono, error=reason
        )
        self._completions[intent_id] = result
        self._append_completion(result)
        return result

    def _ack(
        self,
        intent: ActionIntent,
        status: ActionAckStatus,
        reason: str,
        now_mono: float,
    ) -> ActionAck:
        return ActionAck(
            intent.intent_id,
            intent.action,
            status,
            reason,
            event_id=f"ack:{intent.intent_id}:1",
            created_at_mono=now_mono,
        )

    def _duplicate_ack(self, intent: ActionIntent, now_mono: float) -> ActionAck | None:
        previous_intent_id = self._ack_intent_by_idempotency_key.get(
            intent.idempotency_key
        )
        if intent.intent_id in self._acks:
            previous = self._acks[intent.intent_id]
        elif previous_intent_id is not None:
            previous = self._acks[previous_intent_id]
        else:
            return None
        ack = ActionAck(
            intent.intent_id,
            intent.action,
            ActionAckStatus.DUPLICATE,
            "duplicate intent",
            previous.status.value,
            event_id=f"ack:{intent.intent_id}:duplicate",
            created_at_mono=now_mono,
        )
        self._append_ack(ack)
        return ack

    def _completion_from_task(
        self,
        intent_id: str,
        completed: TransferTask,
        *,
        now_mono: float | None,
        error: str | None = None,
    ) -> ActionCompletion:
        record = self.residency_table.get(completed.cache_block_key)
        status = _STATUS_MAP[completed.status]
        resolved_error = error
        if resolved_error is None and completed.status not in {
            TransferStatus.COMPLETED,
            TransferStatus.POLICY_STALE,
        }:
            resolved_error = completed.status.value
        return ActionCompletion(
            intent_id=intent_id,
            task_id=completed.task_id,
            status=status,
            cache_block_key=completed.cache_block_key,
            location_version_after=record.location_version,
            error=resolved_error,
            event_id=f"completion:{intent_id}:{completed.status.value}",
            created_at_mono=completed.created_at_mono if now_mono is None else now_mono,
        )

    def _append_ack(self, ack: ActionAck) -> None:
        if self.replay_log is not None:
            self.replay_log.append(
                "action_ack",
                created_at_mono=ack.created_at_mono or 0.0,
                event_id=ack.event_id,
                payload={
                    "intent_id": ack.intent_id,
                    "action": ack.action.value,
                    "status": ack.status.value,
                    "reason": ack.reason,
                    "previous_result": ack.previous_result,
                },
            )

    def _append_completion(self, completion: ActionCompletion) -> None:
        if self.replay_log is not None:
            self.replay_log.append(
                "action_completion",
                created_at_mono=completion.created_at_mono or 0.0,
                event_id=completion.event_id,
                payload={
                    "intent_id": completion.intent_id,
                    "task_id": completion.task_id,
                    "status": completion.status.value,
                    "location_version_after": completion.location_version_after,
                    "error": completion.error,
                },
            )
