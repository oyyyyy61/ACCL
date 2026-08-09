"""System lifecycle arbitration boundary for policy intents."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from offload.core.schema import PolicyIntent, PolicyIntentAction, SegmentMeta
from offload.core.types import KVLocation


class LifecycleDecisionStatus(str, Enum):
    ACCEPTED = "accepted"
    DEFERRED = "deferred"
    REJECTED = "rejected"


class SystemAction(str, Enum):
    PROTECT_GPU = "protect_gpu"
    SCHEDULE_D2H = "schedule_d2h"
    SCHEDULE_H2D = "schedule_h2d"
    MARK_RECLAIMABLE = "mark_reclaimable"
    RELEASE = "release"
    NOOP = "noop"


@dataclass(frozen=True)
class LifecycleDecision:
    intent: PolicyIntent
    status: LifecycleDecisionStatus
    system_action: SystemAction
    reason: str


@dataclass(frozen=True)
class SystemLifecycleConfig:
    allow_direct_release: bool = True
    require_cpu_capacity_for_offload: bool = True
    require_gpu_capacity_for_prefetch: bool = True


@dataclass(frozen=True)
class SystemPressure:
    gpu_pressure: float | None = None
    cpu_pressure: float | None = None
    gpu_capacity_available: bool = True
    cpu_capacity_available: bool = True


class SystemLifecycleAdapter:
    """Translates application policy intent into system-layer action decisions."""

    def __init__(self, config: SystemLifecycleConfig | None = None) -> None:
        self.config = config or SystemLifecycleConfig()

    def arbitrate(
        self,
        intents: list[PolicyIntent],
        segments_by_id: dict[str, SegmentMeta],
        *,
        pressure: SystemPressure | None = None,
    ) -> list[LifecycleDecision]:
        pressure = pressure or SystemPressure()
        return [
            self._arbitrate_one(intent, segments_by_id.get(intent.segment_id), pressure)
            for intent in intents
        ]

    def _arbitrate_one(
        self,
        intent: PolicyIntent,
        segment: SegmentMeta | None,
        pressure: SystemPressure,
    ) -> LifecycleDecision:
        if segment is None:
            return self._decision(
                intent,
                LifecycleDecisionStatus.REJECTED,
                SystemAction.NOOP,
                "missing segment metadata",
            )
        if segment.location in {KVLocation.D2H_COPYING, KVLocation.H2D_COPYING}:
            return self._decision(
                intent,
                LifecycleDecisionStatus.DEFERRED,
                SystemAction.NOOP,
                "copy in progress",
            )
        if intent.action == PolicyIntentAction.KEEP_GPU_PROTECTED:
            return self._decision(
                intent,
                LifecycleDecisionStatus.ACCEPTED,
                SystemAction.PROTECT_GPU,
                "GPU protection accepted",
            )
        if intent.action == PolicyIntentAction.OFFLOAD_ELIGIBLE:
            return self._decision(
                intent,
                LifecycleDecisionStatus.DEFERRED,
                SystemAction.NOOP,
                "offload eligible but not requested",
            )
        if intent.action == PolicyIntentAction.OFFLOAD_REQUEST:
            if segment.location != KVLocation.GPU:
                return self._decision(
                    intent,
                    LifecycleDecisionStatus.REJECTED,
                    SystemAction.NOOP,
                    "offload source is not GPU resident",
                )
            if (
                self.config.require_cpu_capacity_for_offload
                and not pressure.cpu_capacity_available
            ):
                return self._decision(
                    intent,
                    LifecycleDecisionStatus.DEFERRED,
                    SystemAction.NOOP,
                    "CPU capacity unavailable",
                )
            return self._decision(
                intent,
                LifecycleDecisionStatus.ACCEPTED,
                SystemAction.SCHEDULE_D2H,
                "D2H offload accepted",
            )
        if intent.action == PolicyIntentAction.PREFETCH_GPU:
            if segment.location != KVLocation.CPU:
                return self._decision(
                    intent,
                    LifecycleDecisionStatus.REJECTED,
                    SystemAction.NOOP,
                    "prefetch source is not CPU resident",
                )
            if (
                self.config.require_gpu_capacity_for_prefetch
                and not pressure.gpu_capacity_available
            ):
                return self._decision(
                    intent,
                    LifecycleDecisionStatus.DEFERRED,
                    SystemAction.NOOP,
                    "GPU capacity unavailable",
                )
            return self._decision(
                intent,
                LifecycleDecisionStatus.ACCEPTED,
                SystemAction.SCHEDULE_H2D,
                "H2D prefetch accepted",
            )
        if intent.action == PolicyIntentAction.RECLAIMABLE:
            return self._decision(
                intent,
                LifecycleDecisionStatus.ACCEPTED,
                SystemAction.MARK_RECLAIMABLE,
                "reclaimable intent recorded",
            )
        if intent.action == PolicyIntentAction.RELEASE:
            if not self.config.allow_direct_release:
                return self._decision(
                    intent,
                    LifecycleDecisionStatus.DEFERRED,
                    SystemAction.MARK_RECLAIMABLE,
                    "direct release disabled",
                )
            return self._decision(
                intent,
                LifecycleDecisionStatus.ACCEPTED,
                SystemAction.RELEASE,
                "direct release accepted",
            )
        return self._decision(
            intent,
            LifecycleDecisionStatus.REJECTED,
            SystemAction.NOOP,
            "unsupported policy intent",
        )

    @staticmethod
    def _decision(
        intent: PolicyIntent,
        status: LifecycleDecisionStatus,
        system_action: SystemAction,
        reason: str,
    ) -> LifecycleDecision:
        return LifecycleDecision(
            intent=intent,
            status=status,
            system_action=system_action,
            reason=reason,
        )
