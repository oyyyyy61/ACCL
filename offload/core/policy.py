"""Layered L0/L1/L2 KV cache placement policy."""

from dataclasses import dataclass
from enum import Enum

from offload.core.types import KVBlockEntry, SegmentType


class SegmentAction(str, Enum):
    PROTECT = "protect"
    KEEP_GPU = "keep_gpu"
    OFFLOAD_ELIGIBLE = "offload_eligible"
    OFFLOAD_CPU = "offload_cpu"
    MARK_RECLAIMABLE = "mark_reclaimable"
    RELEASE = "release"


@dataclass(frozen=True)
class SegmentDecision:
    request_id: str
    logical_block_id: int
    segment_type: SegmentType
    action: SegmentAction
    priority: int
    reason: str


@dataclass(frozen=True)
class OffloadPolicyConfig:
    """Config for the first layered L0/L1/L2 offload selector."""

    enabled: bool = True
    min_predicted_tool_ms: float = 0.0
    offload_unknown_tool_time: bool = True
    gpu_pressure_threshold: float | None = 0.85
    l1_ttl_ms: float | None = None
    l2_history_pressure_threshold: float = 0.5
    release_l2_dead: bool = True
    protect_shared_blocks: bool = True
    offload_segment_types: tuple[SegmentType, ...] = (
        SegmentType.L1,
        SegmentType.L2_RESUME,
        SegmentType.L2_HISTORY,
    )


class LayeredOffloadSelector:
    """Selects KV blocks according to L0/L1/L2 reuse value."""

    def __init__(self, config: OffloadPolicyConfig | None = None) -> None:
        self.config = config or OffloadPolicyConfig()

    def decide(
        self,
        entries: list[KVBlockEntry],
        predicted_tool_ms: float | None = None,
        gpu_pressure: float | None = None,
    ) -> list[SegmentDecision]:
        return [
            self._decide_one(entry, predicted_tool_ms, gpu_pressure)
            for entry in entries
        ]

    def select_offload_ids(
        self,
        entries: list[KVBlockEntry],
        predicted_tool_ms: float | None = None,
        gpu_pressure: float | None = None,
        max_blocks: int | None = None,
    ) -> list[int]:
        decisions = self.decide(entries, predicted_tool_ms, gpu_pressure)
        offload_decisions = [
            decision
            for decision in decisions
            if decision.action == SegmentAction.OFFLOAD_CPU
        ]
        if max_blocks is not None and len(offload_decisions) > max_blocks:
            offload_decisions = sorted(
                offload_decisions,
                key=lambda decision: (decision.priority, decision.logical_block_id),
            )[:max_blocks]
        return sorted(decision.logical_block_id for decision in offload_decisions)

    def _decide_one(
        self,
        entry: KVBlockEntry,
        predicted_tool_ms: float | None,
        gpu_pressure: float | None,
    ) -> SegmentDecision:
        if not self.config.enabled:
            return self._decision(entry, SegmentAction.KEEP_GPU, 100, "policy disabled")

        if self.config.protect_shared_blocks and entry.ref_count > 1:
            return self._decision(
                entry,
                SegmentAction.PROTECT,
                0,
                f"shared ref_count={entry.ref_count}",
            )

        if entry.segment_type == SegmentType.L0:
            return self._decision(
                entry,
                SegmentAction.PROTECT,
                0,
                "L0 active workflow root prefix",
            )

        if entry.segment_type == SegmentType.L2_DEAD:
            if self.config.release_l2_dead:
                return self._decision(
                    entry,
                    SegmentAction.RELEASE,
                    5,
                    "L2 dead release",
                )
            return self._decision(entry, SegmentAction.OFFLOAD_CPU, 10, "L2 dead")

        if entry.segment_type not in self.config.offload_segment_types:
            return self._decision(
                entry,
                SegmentAction.KEEP_GPU,
                100,
                f"{entry.segment_type} is not offload-enabled",
            )

        if entry.segment_type == SegmentType.L1:
            ttl_ms = (
                self.config.min_predicted_tool_ms
                if self.config.l1_ttl_ms is None
                else self.config.l1_ttl_ms
            )
            ttl_expired = self._tool_wait_allows(ttl_ms, predicted_tool_ms)
            pressure_high = self._pressure_high(gpu_pressure)
            if ttl_expired and pressure_high:
                return self._decision(
                    entry,
                    SegmentAction.OFFLOAD_CPU,
                    30,
                    "L1 TTL expired and GPU pressure high",
                )
            if ttl_expired:
                return self._decision(
                    entry,
                    SegmentAction.OFFLOAD_ELIGIBLE,
                    70,
                    "L1 TTL expired without GPU pressure",
                )
            return self._decision(entry, SegmentAction.KEEP_GPU, 80, "L1 TTL active")

        if entry.segment_type == SegmentType.L2_RESUME:
            if self._tool_wait_allows(
                self.config.min_predicted_tool_ms,
                predicted_tool_ms,
            ) or self._pressure_high(gpu_pressure):
                return self._decision(
                    entry,
                    SegmentAction.OFFLOAD_CPU,
                    20,
                    "L2 resume can reload",
                )
            return self._decision(
                entry,
                SegmentAction.KEEP_GPU,
                80,
                "L2 resume wait too short",
            )

        if entry.segment_type == SegmentType.L2_HISTORY:
            if self._history_pressure_high(gpu_pressure) or self._tool_wait_allows(
                self.config.min_predicted_tool_ms,
                predicted_tool_ms,
            ):
                return self._decision(
                    entry,
                    SegmentAction.OFFLOAD_CPU,
                    10,
                    "L2 history low reuse",
                )
            return self._decision(
                entry,
                SegmentAction.KEEP_GPU,
                70,
                "L2 history pressure low",
            )

        return self._decision(entry, SegmentAction.KEEP_GPU, 100, "unknown segment")

    def _tool_wait_allows(
        self,
        threshold_ms: float,
        predicted_tool_ms: float | None,
    ) -> bool:
        if predicted_tool_ms is None:
            return self.config.offload_unknown_tool_time
        return predicted_tool_ms >= threshold_ms

    def _pressure_high(self, gpu_pressure: float | None) -> bool:
        return (
            self.config.gpu_pressure_threshold is not None
            and gpu_pressure is not None
            and gpu_pressure >= self.config.gpu_pressure_threshold
        )

    def _history_pressure_high(self, gpu_pressure: float | None) -> bool:
        return (
            gpu_pressure is not None
            and gpu_pressure >= self.config.l2_history_pressure_threshold
        )

    @staticmethod
    def _decision(
        entry: KVBlockEntry,
        action: SegmentAction,
        priority: int,
        reason: str,
    ) -> SegmentDecision:
        return SegmentDecision(
            request_id=entry.request_id,
            logical_block_id=entry.logical_block_id,
            segment_type=entry.segment_type,
            action=action,
            priority=priority,
            reason=reason,
        )
