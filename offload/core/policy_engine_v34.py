"""v3.4 shadow policy engine.

This module emits ActionIntent objects only. It does not reserve blocks, submit
copies, or mutate residency state.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import count

from offload.core.action_intent import ActionIntent, ActionPriority, ActionType
from offload.core.block_policy import BlockPolicy
from offload.runtime.residency import BlockResidencyRecord, ResidencyState
from offload.core.segment_binding import RetentionClass, TaskTier


class PressureLevel(str, Enum):
    LOW = "LOW"
    MID = "MID"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class PressureSnapshot:
    gpu: PressureLevel = PressureLevel.LOW
    cpu: PressureLevel = PressureLevel.LOW
    cpu_space_available: bool = True
    gpu_space_available: bool = True

    @property
    def gpu_mid_or_higher(self) -> bool:
        return self.gpu in {PressureLevel.MID, PressureLevel.HIGH, PressureLevel.CRITICAL}

    @property
    def gpu_high_or_critical(self) -> bool:
        return self.gpu in {PressureLevel.HIGH, PressureLevel.CRITICAL}

    @property
    def cpu_high_or_critical(self) -> bool:
        return self.cpu in {PressureLevel.HIGH, PressureLevel.CRITICAL}

    @property
    def combined_capacity_pressure(self) -> bool:
        return self.gpu_high_or_critical and self.cpu_high_or_critical


@dataclass(frozen=True)
class CopyQueueSnapshot:
    estimated_d2h_seconds: float = 0.05
    estimated_h2d_seconds: float = 0.05
    expected_cpu_residence_min_seconds: float = 0.0
    queue_delay_seconds: float = 0.0


@dataclass(frozen=True)
class PolicyEngineConfig:
    safety_margin_seconds: float = 0.01
    intent_ttl_seconds: float = 30.0
    prefetch_window_seconds: float = 0.05


class PolicyEngine:
    """Emits v3.4 ActionIntent objects without executing copies."""

    def __init__(self, config: PolicyEngineConfig | None = None) -> None:
        self.config = config or PolicyEngineConfig()
        self._ids = count(1)

    def decide(
        self,
        policy: BlockPolicy,
        residency: BlockResidencyRecord,
        *,
        now_mono: float,
        pressure: PressureSnapshot | None = None,
        copy_queue: CopyQueueSnapshot | None = None,
    ) -> list[ActionIntent]:
        pressure = pressure or PressureSnapshot()
        copy_queue = copy_queue or CopyQueueSnapshot()
        required = self.decide_required_now(
            policy,
            residency,
            now_mono=now_mono,
            ttl_seconds=self.config.intent_ttl_seconds,
        )
        if policy.required_now:
            return required
        if policy.has_active_lease and policy.effective_deadline_mono is not None:
            if now_mono < policy.effective_deadline_mono:
                return []
        prefetch = self._maybe_prefetch(policy, residency, now_mono)
        if prefetch is not None:
            return [prefetch]
        if policy.retention_class != RetentionClass.CURRENT_WORKFLOW:
            return self._decide_retention(policy, residency, now_mono, pressure)
        return self._decide_current_workflow(
            policy,
            residency,
            now_mono,
            pressure,
            copy_queue,
        )

    def decide_required_now(
        self,
        policy: BlockPolicy,
        residency: BlockResidencyRecord,
        *,
        now_mono: float,
        ttl_seconds: float | None = None,
    ) -> list[ActionIntent]:
        ttl = self.config.intent_ttl_seconds if ttl_seconds is None else ttl_seconds
        if not policy.required_now:
            return []
        if residency.state in {ResidencyState.GPU_ONLY, ResidencyState.GPU_AND_CPU}:
            return []
        if residency.state == ResidencyState.H2D_COPYING:
            return []
        if residency.state == ResidencyState.CPU_ONLY:
            return [
                self._intent(
                    ActionType.RESTORE_H2D,
                    ActionPriority.REQUIRED_NOW_H2D,
                    policy,
                    residency,
                    now_mono,
                    ttl,
                    "required_now_cpu_only_restore",
                    deadline_mono=now_mono,
                )
            ]
        if residency.state == ResidencyState.D2H_COPYING:
            return [
                self._intent(
                    ActionType.CANCEL_ACTION,
                    ActionPriority.REQUIRED_NOW_H2D,
                    policy,
                    residency,
                    now_mono,
                    ttl,
                    "required_now_cancel_pending_drop_gpu",
                    deadline_mono=now_mono,
                )
            ]
        if residency.state == ResidencyState.FREED:
            return [
                self._intent(
                    ActionType.REBUILD_BY_PREFILL,
                    ActionPriority.REQUIRED_NOW_H2D,
                    policy,
                    residency,
                    now_mono,
                    ttl,
                    "required_now_freed_rebuild",
                    deadline_mono=now_mono,
                )
            ]
        return []

    def prefetch_complete_deadline(self, policy: BlockPolicy) -> float | None:
        if policy.next_use_lower_bound is None:
            return None
        return policy.next_use_lower_bound - self.config.safety_margin_seconds

    def offload_window_sufficient(
        self,
        policy: BlockPolicy,
        *,
        now_mono: float,
        copy_queue: CopyQueueSnapshot,
    ) -> bool:
        if policy.next_use_lower_bound is None:
            return False
        available_window = policy.next_use_lower_bound - now_mono
        required_window = (
            copy_queue.estimated_d2h_seconds
            + copy_queue.expected_cpu_residence_min_seconds
            + copy_queue.estimated_h2d_seconds
            + copy_queue.queue_delay_seconds
            + self.config.safety_margin_seconds
        )
        return available_window > required_window

    def _maybe_prefetch(
        self,
        policy: BlockPolicy,
        residency: BlockResidencyRecord,
        now_mono: float,
    ) -> ActionIntent | None:
        deadline = self.prefetch_complete_deadline(policy)
        if deadline is None or residency.state != ResidencyState.CPU_ONLY:
            return None
        if now_mono >= deadline - self.config.prefetch_window_seconds:
            return self._intent(
                ActionType.RESTORE_H2D,
                ActionPriority.DEADLINE_PREFETCH_H2D,
                policy,
                residency,
                now_mono,
                self.config.intent_ttl_seconds,
                "prefetch_deadline_approaching",
                deadline_mono=deadline,
            )
        return None

    def _decide_current_workflow(
        self,
        policy: BlockPolicy,
        residency: BlockResidencyRecord,
        now_mono: float,
        pressure: PressureSnapshot,
        copy_queue: CopyQueueSnapshot,
    ) -> list[ActionIntent]:
        if residency.state != ResidencyState.GPU_ONLY:
            return []
        if policy.has_unknown_next_use:
            if policy.effective_tier == TaskTier.L0:
                return []
            if policy.effective_tier == TaskTier.L1 and not pressure.gpu_high_or_critical:
                return []
            if policy.effective_tier == TaskTier.L2 and not pressure.gpu_mid_or_higher:
                return []
        elif not self.offload_window_sufficient(policy, now_mono=now_mono, copy_queue=copy_queue):
            return []
        if policy.effective_tier == TaskTier.L2 and pressure.gpu_mid_or_higher and pressure.cpu_space_available:
            return [self._offload_intent(policy, residency, now_mono, ActionPriority.L2_D2H, "l2_offload_window_sufficient")]
        if policy.effective_tier == TaskTier.L1 and pressure.gpu_high_or_critical and pressure.cpu_space_available:
            return [self._offload_intent(policy, residency, now_mono, ActionPriority.L1_D2H, "l1_gpu_pressure_offload")]
        return []

    def _decide_retention(
        self,
        policy: BlockPolicy,
        residency: BlockResidencyRecord,
        now_mono: float,
        pressure: PressureSnapshot,
    ) -> list[ActionIntent]:
        cls = policy.retention_class
        if cls == RetentionClass.GLOBAL_CACHE:
            if residency.state == ResidencyState.GPU_ONLY and pressure.gpu_high_or_critical and pressure.cpu_space_available:
                return [self._offload_intent(policy, residency, now_mono, ActionPriority.CACHE_EVICTABLE_D2H, "global_cache_gpu_pressure")]
            return []
        if cls == RetentionClass.POST_WORKFLOW_COLD:
            if residency.state == ResidencyState.GPU_ONLY and pressure.gpu_mid_or_higher and pressure.cpu_space_available:
                return [self._offload_intent(policy, residency, now_mono, ActionPriority.CACHE_EVICTABLE_D2H, "post_workflow_cold_offload")]
            if residency.state == ResidencyState.GPU_AND_CPU and pressure.cpu_high_or_critical:
                return [self._drop_cpu_intent(policy, residency, now_mono, "post_workflow_cpu_pressure_drop_cpu")]
            return []
        if cls == RetentionClass.CACHE_EVICTABLE:
            if residency.state == ResidencyState.GPU_ONLY and pressure.cpu_space_available:
                return [self._offload_intent(policy, residency, now_mono, ActionPriority.CACHE_EVICTABLE_D2H, "cache_evictable_offload")]
            if residency.state == ResidencyState.GPU_AND_CPU and pressure.gpu_mid_or_higher:
                return [self._drop_gpu_intent(policy, residency, now_mono, "cache_evictable_drop_gpu_duplicate")]
            if residency.state == ResidencyState.CPU_ONLY and pressure.combined_capacity_pressure:
                return [self._final_reclaim_intent(policy, residency, now_mono, "cache_evictable_combined_pressure_reclaim")]
            return []
        if cls == RetentionClass.SEMANTIC_DEAD:
            if policy.active_binding_count == 0 and residency.inflight_transfer_task_id is None:
                return [self._final_reclaim_intent(policy, residency, now_mono, "semantic_dead_reclaim")]
        return []

    def _offload_intent(self, policy: BlockPolicy, residency: BlockResidencyRecord, now_mono: float, priority: ActionPriority, reason: str) -> ActionIntent:
        return self._intent(ActionType.OFFLOAD_D2H, priority, policy, residency, now_mono, self.config.intent_ttl_seconds, reason)

    def _drop_gpu_intent(self, policy: BlockPolicy, residency: BlockResidencyRecord, now_mono: float, reason: str) -> ActionIntent:
        return self._intent(ActionType.DROP_GPU_COPY, ActionPriority.CACHE_EVICTABLE_D2H, policy, residency, now_mono, self.config.intent_ttl_seconds, reason)

    def _drop_cpu_intent(self, policy: BlockPolicy, residency: BlockResidencyRecord, now_mono: float, reason: str) -> ActionIntent:
        return self._intent(ActionType.DROP_CPU_COPY, ActionPriority.CACHE_EVICTABLE_D2H, policy, residency, now_mono, self.config.intent_ttl_seconds, reason)

    def _final_reclaim_intent(self, policy: BlockPolicy, residency: BlockResidencyRecord, now_mono: float, reason: str) -> ActionIntent:
        priority = ActionPriority.SEMANTIC_DEAD_RECLAIM if policy.retention_class == RetentionClass.SEMANTIC_DEAD else ActionPriority.CACHE_EVICTABLE_D2H
        return self._intent(ActionType.FINAL_RECLAIM, priority, policy, residency, now_mono, self.config.intent_ttl_seconds, reason)

    def _intent(
        self,
        action: ActionType,
        priority: ActionPriority,
        policy: BlockPolicy,
        residency: BlockResidencyRecord,
        now_mono: float,
        ttl_seconds: float,
        reason_code: str,
        *,
        deadline_mono: float | None = None,
    ) -> ActionIntent:
        serial = next(self._ids)
        return ActionIntent(
            intent_id=f"intent-{serial}",
            idempotency_key=(
                f"{action.value}:{policy.cache_block_key.block_hash}:"
                f"{policy.block_policy_version}:{residency.location_version}:"
                f"{residency.content_version}"
            ),
            attempt=1,
            action=action,
            cache_block_key=policy.cache_block_key,
            expected_block_policy_version=policy.block_policy_version,
            expected_location_version=residency.location_version,
            expected_content_version=residency.content_version,
            priority=priority,
            deadline_mono=deadline_mono,
            reason_code=reason_code,
            created_at_mono=now_mono,
            expires_at_mono=now_mono + ttl_seconds,
        )
