"""Placement policy engine that turns schema state into policy intents."""

from __future__ import annotations

from dataclasses import dataclass

from offload.core.schema import (
    PolicyIntent,
    PolicyIntentAction,
    ProgramState,
    SegmentMeta,
    TTLState,
    WorkflowPhase,
)
from offload.core.types import KVLocation, SegmentType


@dataclass(frozen=True)
class PlacementPolicyConfig:
    gpu_pressure_threshold: float = 0.85
    d2h_ms: float = 50.0
    h2d_ms: float = 50.0
    safety_margin_ms: float = 10.0
    release_l2_dead: bool = True
    protect_active_node_segments: bool = True


class PlacementPolicyEngine:
    """Applies placement guards and emits application-layer PolicyIntent."""

    def __init__(self, config: PlacementPolicyConfig | None = None) -> None:
        self.config = config or PlacementPolicyConfig()

    def decide(
        self,
        program_state: ProgramState,
        segments: list[SegmentMeta],
        *,
        current_time_ms: float,
        gpu_pressure: float | None = None,
    ) -> list[PolicyIntent]:
        intents = []
        for segment in segments:
            intent = self._decide_one(
                program_state,
                segment,
                current_time_ms=current_time_ms,
                gpu_pressure=gpu_pressure,
            )
            if intent is not None:
                intents.append(intent)
        return intents

    def _decide_one(
        self,
        program_state: ProgramState,
        segment: SegmentMeta,
        *,
        current_time_ms: float,
        gpu_pressure: float | None,
    ) -> PolicyIntent | None:
        if segment.location in {KVLocation.D2H_COPYING, KVLocation.H2D_COPYING}:
            return self._intent(
                segment,
                PolicyIntentAction.KEEP_GPU_PROTECTED,
                0,
                "copy in progress",
            )

        if self._prefetch_due(segment, current_time_ms):
            return self._intent(
                segment,
                PolicyIntentAction.PREFETCH_GPU,
                15,
                "CPU-resident segment reached prefetch window",
            )

        if segment.task_tier == SegmentType.L0:
            if segment.location == KVLocation.CPU:
                return self._intent(
                    segment,
                    PolicyIntentAction.PREFETCH_GPU,
                    0,
                    "active workflow L0 should be GPU resident",
                )
            return self._intent(
                segment,
                PolicyIntentAction.KEEP_GPU_PROTECTED,
                0,
                "active workflow L0 protected",
            )

        if segment.task_tier == SegmentType.L2_DEAD:
            if self.config.release_l2_dead:
                return self._intent(
                    segment,
                    PolicyIntentAction.RELEASE,
                    5,
                    "L2 dead direct release",
                )
            return self._intent(
                segment,
                PolicyIntentAction.RECLAIMABLE,
                10,
                "L2 dead reclaimable",
            )

        if segment.reclaimable:
            return self._intent(
                segment,
                PolicyIntentAction.RECLAIMABLE,
                20,
                "segment marked reclaimable",
            )

        if (
            self.config.protect_active_node_segments
            and program_state.workflow_phase == WorkflowPhase.ACTIVE
            and segment.node_id == program_state.active_node_id
            and segment.location == KVLocation.GPU
        ):
            return self._intent(
                segment,
                PolicyIntentAction.KEEP_GPU_PROTECTED,
                5,
                "active node segment protected",
            )

        if segment.location == KVLocation.CPU:
            return None

        if segment.ttl_state == TTLState.TTL_PROTECTED:
            return self._intent(
                segment,
                PolicyIntentAction.KEEP_GPU_PROTECTED,
                40,
                "TTL still protected",
            )

        if not self._ttl_expired(segment, current_time_ms):
            return self._intent(
                segment,
                PolicyIntentAction.KEEP_GPU_PROTECTED,
                50,
                "TTL not expired",
            )

        if self._next_use_too_near(segment, current_time_ms):
            return self._intent(
                segment,
                PolicyIntentAction.KEEP_GPU_PROTECTED,
                25,
                "next use too near for safe offload",
            )

        if segment.task_tier == SegmentType.L1:
            if self._pressure_high(gpu_pressure):
                return self._intent(
                    segment,
                    PolicyIntentAction.OFFLOAD_REQUEST,
                    30,
                    "L1 TTL expired and GPU pressure high",
                )
            return self._intent(
                segment,
                PolicyIntentAction.OFFLOAD_ELIGIBLE,
                70,
                "L1 TTL expired without GPU pressure",
            )

        if segment.task_tier == SegmentType.L2_RESUME:
            return self._intent(
                segment,
                PolicyIntentAction.OFFLOAD_REQUEST,
                20,
                "L2 resume TTL expired and copy-safe",
            )

        if segment.task_tier == SegmentType.L2_HISTORY:
            return self._intent(
                segment,
                PolicyIntentAction.OFFLOAD_REQUEST,
                10,
                "L2 history TTL expired and copy-safe",
            )

        return self._intent(
            segment,
            PolicyIntentAction.KEEP_GPU_PROTECTED,
            100,
            "no placement rule matched",
        )

    def _ttl_expired(self, segment: SegmentMeta, current_time_ms: float) -> bool:
        if segment.ttl_state == TTLState.OFFLOAD_ELIGIBLE:
            return True
        return (
            segment.ttl_deadline is not None
            and current_time_ms >= segment.ttl_deadline
        )

    def _next_use_too_near(
        self,
        segment: SegmentMeta,
        current_time_ms: float,
    ) -> bool:
        if segment.next_use_time is None:
            return False
        copy_window = (
            self.config.d2h_ms
            + self.config.h2d_ms
            + self.config.safety_margin_ms
        )
        return segment.next_use_time - current_time_ms <= copy_window

    def _prefetch_due(
        self,
        segment: SegmentMeta,
        current_time_ms: float,
    ) -> bool:
        return (
            segment.location == KVLocation.CPU
            and segment.prefetch_start is not None
            and current_time_ms >= segment.prefetch_start
        )

    def _pressure_high(self, gpu_pressure: float | None) -> bool:
        return (
            gpu_pressure is not None
            and gpu_pressure >= self.config.gpu_pressure_threshold
        )

    @staticmethod
    def _intent(
        segment: SegmentMeta,
        action: PolicyIntentAction,
        priority: int,
        reason: str,
    ) -> PolicyIntent:
        return PolicyIntent(
            action=action,
            program_id=segment.program_id,
            request_id=segment.request_id,
            segment_id=segment.segment_id,
            logical_block_ids=segment.logical_block_ids,
            task_tier=segment.task_tier,
            priority=priority,
            reason=reason,
            ttl_epoch=segment.ttl_epoch,
            metadata={
                "node_id": segment.node_id,
                "location": segment.location.value,
                "ttl_state": segment.ttl_state.value,
                "next_use_time": segment.next_use_time,
                "prefetch_start": segment.prefetch_start,
            },
        )
