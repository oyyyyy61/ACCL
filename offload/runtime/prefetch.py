"""Prefetch planning helpers for v3.4 DAG next-use."""

from __future__ import annotations

from dataclasses import dataclass

from offload.core.action_intent import ActionIntent, ActionPriority, ActionType
from offload.core.block_policy import BlockPolicy
from offload.runtime.metrics_v34 import V34Metrics
from offload.core.policy_engine_v34 import PolicyEngine, PolicyEngineConfig
from offload.runtime.residency import BlockResidencyRecord, ResidencyState


@dataclass(frozen=True)
class PrefetchDecision:
    intent: ActionIntent | None
    deadline_mono: float | None
    late: bool
    reason: str


class PrefetchPlanner:
    """Creates conservative H2D prefetch intents from BlockPolicy next-use fields."""

    def __init__(self, *, config: PolicyEngineConfig | None = None, metrics: V34Metrics | None = None) -> None:
        self.engine = PolicyEngine(config)
        self.metrics = metrics

    def plan(self, policy: BlockPolicy, residency: BlockResidencyRecord, *, now_mono: float) -> PrefetchDecision:
        deadline = self.engine.prefetch_complete_deadline(policy)
        if deadline is None:
            return PrefetchDecision(None, None, False, "no_known_next_use_lower_bound")
        late = now_mono > deadline
        if late and self.metrics is not None:
            self.metrics.record_late_prefetch()
        if policy.has_unknown_next_use:
            return PrefetchDecision(None, deadline, late, "unknown_next_use_requires_policy_pressure_path")
        if residency.state != ResidencyState.CPU_ONLY:
            return PrefetchDecision(None, deadline, late, "not_cpu_only")
        intents = self.engine.decide(policy, residency, now_mono=now_mono)
        intent = intents[0] if intents else None
        if intent is None:
            return PrefetchDecision(None, deadline, late, "outside_prefetch_window")
        if intent.action != ActionType.RESTORE_H2D or intent.priority != ActionPriority.DEADLINE_PREFETCH_H2D:
            return PrefetchDecision(None, deadline, late, "policy_did_not_emit_deadline_prefetch")
        return PrefetchDecision(intent, deadline, late, "deadline_prefetch")
