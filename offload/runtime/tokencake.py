"""Event-driven runtime state for Tokencake offload and predictive upload."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from offload.core.tokencake import (
    FunctionDurationPredictor,
    TimeSchedulerDecision,
    TimeSchedulerPolicy,
    TokencakeConfig,
    WaitingRequest,
    gradual_reservation_targets,
)


class TokencakeActionKind(str, Enum):
    OFFLOAD_D2H = "offload_d2h"
    RESERVE_GPU = "reserve_gpu"
    PREFETCH_H2D = "prefetch_h2d"


class FunctionCallState(str, Enum):
    GPU_RESIDENT = "gpu_resident"
    OFFLOADING = "offloading"
    CPU_RESIDENT = "cpu_resident"
    RESERVING = "reserving"
    PREFETCHING = "prefetching"
    GPU_READY = "gpu_ready"
    FINISHED = "finished"


@dataclass(frozen=True)
class TokencakeAction:
    call_id: str
    kind: TokencakeActionKind
    due_ms: float
    target_blocks: int
    reason: str
    fallback: bool = False


@dataclass
class FunctionCallRecord:
    call_id: str
    function_type: str
    agent_id: str
    started_ms: float
    num_blocks: int
    decision: TimeSchedulerDecision
    state: FunctionCallState
    prefetch_due_ms: float | None
    reservation_actions: list[TokencakeAction] = field(default_factory=list)
    emitted_reservation_targets: set[int] = field(default_factory=set)
    reserved_blocks: int = 0
    finished_ms: float | None = None
    fallback_prefetch: bool = False


class TokencakeTimeScheduler:
    """Coordinates call events, prediction feedback, and transfer actions."""

    def __init__(self, config: TokencakeConfig | None = None) -> None:
        self.config = config or TokencakeConfig()
        self.predictor = FunctionDurationPredictor(self.config)
        self.policy = TimeSchedulerPolicy(self.config)
        self.calls: dict[str, FunctionCallRecord] = {}
        self.action_counts = {kind.value: 0 for kind in TokencakeActionKind}
        self.fallback_prefetches = 0

    def call_start(
        self,
        *,
        call_id: str,
        function_type: str,
        agent_id: str,
        num_blocks: int,
        now_ms: float,
        throughput_tokens_per_ms: float,
        waiting_requests: tuple[WaitingRequest, ...],
        developer_hint_ms: float | None = None,
        predicted_duration_override_ms: float | None = None,
    ) -> tuple[FunctionCallRecord, tuple[TokencakeAction, ...]]:
        if call_id in self.calls:
            raise ValueError(f"duplicate call_id: {call_id}")
        predicted = (
            max(0.0, float(predicted_duration_override_ms))
            if predicted_duration_override_ms is not None
            else self.predictor.predict(function_type, developer_hint_ms)
        )
        decision = self.policy.decide(
            predicted_function_ms=predicted,
            num_blocks=num_blocks,
            throughput_tokens_per_ms=throughput_tokens_per_ms,
            waiting_requests=waiting_requests,
        )
        actions: list[TokencakeAction] = []
        prefetch_due_ms: float | None = None
        reservation_actions: list[TokencakeAction] = []
        state = FunctionCallState.GPU_RESIDENT
        if decision.should_offload:
            state = FunctionCallState.OFFLOADING
            actions.append(
                TokencakeAction(
                    call_id,
                    TokencakeActionKind.OFFLOAD_D2H,
                    now_ms,
                    num_blocks,
                    "function_call_start",
                )
            )
            prefetch_due_ms = now_ms + max(
                decision.transfer.d2h_ms,
                predicted - decision.transfer.h2d_ms,
            )
            targets = gradual_reservation_targets(
                num_blocks,
                self.config.gradual_reservation_cycles,
            )
            reservation_start = now_ms + decision.transfer.d2h_ms
            span = max(0.0, prefetch_due_ms - reservation_start)
            for index, target in enumerate(targets, 1):
                reservation_actions.append(
                    TokencakeAction(
                        call_id,
                        TokencakeActionKind.RESERVE_GPU,
                        reservation_start + span * index / max(1, len(targets)),
                        target,
                        "gradual_gpu_block_reservation",
                    )
                )
        record = FunctionCallRecord(
            call_id=call_id,
            function_type=function_type,
            agent_id=agent_id,
            started_ms=now_ms,
            num_blocks=num_blocks,
            decision=decision,
            state=state,
            prefetch_due_ms=prefetch_due_ms,
            reservation_actions=reservation_actions,
        )
        self.calls[call_id] = record
        self._count(actions)
        return record, tuple(actions)

    def poll(self, now_ms: float) -> tuple[TokencakeAction, ...]:
        actions: list[TokencakeAction] = []
        for record in self.calls.values():
            if record.state in {
                FunctionCallState.FINISHED,
                FunctionCallState.GPU_READY,
            }:
                continue
            for action in record.reservation_actions:
                if (
                    action.due_ms <= now_ms
                    and action.target_blocks not in record.emitted_reservation_targets
                ):
                    record.emitted_reservation_targets.add(action.target_blocks)
                    record.state = FunctionCallState.RESERVING
                    actions.append(action)
            if (
                record.prefetch_due_ms is not None
                and record.prefetch_due_ms <= now_ms
                and record.state
                in {
                    FunctionCallState.CPU_RESIDENT,
                    FunctionCallState.RESERVING,
                    FunctionCallState.OFFLOADING,
                }
            ):
                record.state = FunctionCallState.PREFETCHING
                actions.append(
                    TokencakeAction(
                        record.call_id,
                        TokencakeActionKind.PREFETCH_H2D,
                        now_ms,
                        record.num_blocks,
                        "predicted_function_completion",
                    )
                )
        self._count(actions)
        return tuple(actions)

    def call_finish(
        self,
        call_id: str,
        *,
        now_ms: float,
    ) -> tuple[TokencakeAction, ...]:
        record = self.calls[call_id]
        record.finished_ms = now_ms
        self.predictor.observe(record.function_type, now_ms - record.started_ms)
        if record.state in {
            FunctionCallState.GPU_RESIDENT,
            FunctionCallState.GPU_READY,
        }:
            record.state = FunctionCallState.FINISHED
            return ()
        if not record.decision.should_offload:
            record.state = FunctionCallState.FINISHED
            return ()
        record.state = FunctionCallState.PREFETCHING
        record.fallback_prefetch = True
        self.fallback_prefetches += 1
        action = TokencakeAction(
            call_id,
            TokencakeActionKind.PREFETCH_H2D,
            now_ms,
            record.num_blocks,
            "unexpected_call_finish",
            fallback=True,
        )
        self._count((action,))
        return (action,)

    def complete_action(
        self,
        action: TokencakeAction,
        *,
        success: bool = True,
    ) -> FunctionCallState:
        record = self.calls[action.call_id]
        if not success:
            if action.kind == TokencakeActionKind.PREFETCH_H2D:
                record.state = FunctionCallState.CPU_RESIDENT
            elif action.kind == TokencakeActionKind.OFFLOAD_D2H:
                record.state = FunctionCallState.GPU_RESIDENT
            return record.state
        if action.kind == TokencakeActionKind.OFFLOAD_D2H:
            record.state = FunctionCallState.CPU_RESIDENT
        elif action.kind == TokencakeActionKind.RESERVE_GPU:
            record.reserved_blocks = max(record.reserved_blocks, action.target_blocks)
            record.state = FunctionCallState.RESERVING
        elif action.kind == TokencakeActionKind.PREFETCH_H2D:
            record.reserved_blocks = record.num_blocks
            record.state = (
                FunctionCallState.FINISHED
                if record.finished_ms is not None
                else FunctionCallState.GPU_READY
            )
        return record.state

    def summary(self) -> dict[str, object]:
        decisions = [record.decision for record in self.calls.values()]
        offloaded = sum(decision.should_offload for decision in decisions)
        prediction_errors = [
            abs(
                (record.finished_ms - record.started_ms)
                - record.decision.predicted_function_ms
            )
            for record in self.calls.values()
            if record.finished_ms is not None
        ]
        return {
            "calls": len(self.calls),
            "offloaded_calls": offloaded,
            "offload_rate": offloaded / len(decisions) if decisions else 0.0,
            "fallback_prefetches": self.fallback_prefetches,
            "action_counts": dict(self.action_counts),
            "prediction_mae_ms": (
                sum(prediction_errors) / len(prediction_errors)
                if prediction_errors
                else None
            ),
            "predictor": self.predictor.snapshot(),
        }

    def _count(
        self, actions: tuple[TokencakeAction, ...] | list[TokencakeAction]
    ) -> None:
        for action in actions:
            self.action_counts[action.kind.value] += 1


class CPUBlockBuffer:
    """Reusable logical CPU block pool matching Tokencake's free-list design."""

    def __init__(self, capacity_blocks: int) -> None:
        if capacity_blocks < 0:
            raise ValueError("capacity_blocks must be non-negative")
        self.capacity_blocks = capacity_blocks
        self._free = list(range(capacity_blocks - 1, -1, -1))
        self._allocated: set[int] = set()
        self.buffer_hits = 0
        self.allocation_failures = 0

    def allocate(self, count: int) -> tuple[int, ...] | None:
        if count < 0:
            raise ValueError("count must be non-negative")
        if count > len(self._free):
            self.allocation_failures += 1
            return None
        blocks = tuple(self._free.pop() for _ in range(count))
        self._allocated.update(blocks)
        self.buffer_hits += count
        return blocks

    def release(self, blocks: tuple[int, ...]) -> None:
        for block in blocks:
            if block not in self._allocated:
                raise ValueError(f"CPU block {block} is not allocated")
            self._allocated.remove(block)
            self._free.append(block)

    def stats(self) -> dict[str, int]:
        return {
            "capacity_blocks": self.capacity_blocks,
            "allocated_blocks": len(self._allocated),
            "free_blocks": len(self._free),
            "buffer_hits": self.buffer_hits,
            "allocation_failures": self.allocation_failures,
        }
