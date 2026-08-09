"""TTL and next-use estimators for application-layer placement policy."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from offload.core.schema import ProgramState, SegmentMeta, TTLState, WorkflowPhase
from offload.core.types import KVLocation, SegmentType


@dataclass(frozen=True)
class TTLEstimatorConfig:
    default_ttl_ms: float = 1000.0
    min_ttl_ms: float = 0.0
    max_ttl_ms: float | None = None
    pressure_cost_factor: float = 0.0
    cost_model_enabled: bool = False
    tool_duration_history_ms: tuple[float, ...] = ()
    cold_start_mean_tool_ms: float | None = None
    prefill_reload_ms_per_token: float = 0.05
    queue_wait_ms: float = 0.0
    memoryfulness: float = 1.0
    average_memory_blocks: float = 1.0
    ref_count_bonus: float = 0.25
    recent_access_bonus: float = 0.10
    candidate_multipliers: tuple[float, ...] = (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
    )


class TTLEstimator:
    """Assigns and refreshes TTL windows for L1/L2 segments."""

    def __init__(self, config: TTLEstimatorConfig | None = None) -> None:
        self.config = config or TTLEstimatorConfig()

    def start_tool_wait_ttl(
        self,
        program_state: ProgramState,
        segments: list[SegmentMeta],
        *,
        current_time_ms: float,
        predicted_tool_ms: float | None = None,
        dag_eta_ms: float | None = None,
        gpu_pressure: float | None = None,
    ) -> list[SegmentMeta]:
        for segment in segments:
            if segment.task_tier == SegmentType.L2_DEAD:
                segment.ttl_state = TTLState.TTL_INVALID
                continue
            if not _ttl_enabled(segment):
                continue
            duration = self.estimate_ttl_duration_ms(
                predicted_tool_ms=predicted_tool_ms,
                dag_eta_ms=dag_eta_ms,
                gpu_pressure=gpu_pressure,
                segment=segment,
            )
            segment.ttl_start_time = current_time_ms
            segment.ttl_duration = duration
            segment.ttl_deadline = current_time_ms + duration
            segment.ttl_epoch = program_state.bump_ttl_epoch(segment.segment_id)
            segment.ttl_state = TTLState.TTL_PROTECTED
        return segments

    def estimate_ttl_duration_ms(
        self,
        *,
        predicted_tool_ms: float | None = None,
        dag_eta_ms: float | None = None,
        gpu_pressure: float | None = None,
        segment: SegmentMeta | None = None,
    ) -> float:
        if self.config.cost_model_enabled and segment is not None:
            return self._estimate_cost_benefit_ttl_duration_ms(
                segment,
                predicted_tool_ms=predicted_tool_ms,
                dag_eta_ms=dag_eta_ms,
                gpu_pressure=gpu_pressure,
            )
        candidates = [self.config.default_ttl_ms]
        if predicted_tool_ms is not None:
            candidates.append(predicted_tool_ms)
        if dag_eta_ms is not None:
            candidates.append(dag_eta_ms)
        duration = min(candidates)
        if gpu_pressure is not None and self.config.pressure_cost_factor > 0:
            duration = duration / (1.0 + gpu_pressure * self.config.pressure_cost_factor)
        duration = max(self.config.min_ttl_ms, duration)
        if self.config.max_ttl_ms is not None:
            duration = min(self.config.max_ttl_ms, duration)
        return duration

    def _estimate_cost_benefit_ttl_duration_ms(
        self,
        segment: SegmentMeta,
        *,
        predicted_tool_ms: float | None,
        dag_eta_ms: float | None,
        gpu_pressure: float | None,
    ) -> float:
        benefit_ms = self._retention_benefit_ms(segment)
        if benefit_ms <= 0:
            return self._clamp_duration(0.0)

        best_tau_ms = 0.0
        best_reward_ms = 0.0
        cost_rate = self._retention_cost_rate(
            segment,
            gpu_pressure=gpu_pressure,
        )
        for tau_ms in self._ttl_candidates_ms(
            predicted_tool_ms=predicted_tool_ms,
            dag_eta_ms=dag_eta_ms,
        ):
            reward_ms = (
                self._finish_within_ttl_probability(tau_ms)
                * benefit_ms
                - cost_rate * tau_ms
            )
            if reward_ms > best_reward_ms:
                best_reward_ms = reward_ms
                best_tau_ms = tau_ms
        return self._clamp_duration(best_tau_ms)

    def _retention_benefit_ms(self, segment: SegmentMeta) -> float:
        token_count = _segment_token_count(segment)
        reuse_count = max(segment.fanout, segment.ref_count, 1)
        reuse_multiplier = 1.0 + max(0, reuse_count - 1) * self.config.ref_count_bonus
        reuse_multiplier += (
            max(0, segment.recent_access_count) * self.config.recent_access_bonus
        )
        cache_miss_cost_ms = (
            token_count
            * max(0.0, self.config.prefill_reload_ms_per_token)
            * reuse_multiplier
        )
        continuity_cost_ms = (
            max(0.0, self.config.queue_wait_ms)
            * max(0.0, self.config.memoryfulness)
            * reuse_multiplier
        )
        return cache_miss_cost_ms + continuity_cost_ms

    def _retention_cost_rate(
        self,
        segment: SegmentMeta,
        *,
        gpu_pressure: float | None,
    ) -> float:
        memory_blocks = max(1, len(segment.logical_block_ids))
        average_blocks = max(1e-6, self.config.average_memory_blocks)
        pressure = max(0.0, gpu_pressure or 0.0)
        pressure_multiplier = 1.0 + pressure * self.config.pressure_cost_factor
        return (memory_blocks / average_blocks) * pressure_multiplier

    def _ttl_candidates_ms(
        self,
        *,
        predicted_tool_ms: float | None,
        dag_eta_ms: float | None,
    ) -> list[float]:
        candidates = {0.0, self.config.default_ttl_ms}
        if predicted_tool_ms is not None:
            candidates.add(max(0.0, predicted_tool_ms))
        if dag_eta_ms is not None:
            candidates.add(max(0.0, dag_eta_ms))
        for duration_ms in self.config.tool_duration_history_ms:
            candidates.add(max(0.0, duration_ms))

        mean_tool_ms = self._cold_start_mean_tool_ms(predicted_tool_ms)
        for multiplier in self.config.candidate_multipliers:
            candidates.add(max(0.0, mean_tool_ms * multiplier))
        return sorted(self._clamp_duration(candidate) for candidate in candidates)

    def _finish_within_ttl_probability(self, tau_ms: float) -> float:
        history = tuple(
            duration_ms
            for duration_ms in self.config.tool_duration_history_ms
            if duration_ms >= 0
        )
        if history:
            finished = sum(1 for duration_ms in history if duration_ms <= tau_ms)
            return finished / len(history)
        mean_tool_ms = self._cold_start_mean_tool_ms(None)
        if mean_tool_ms <= 0:
            return 1.0 if tau_ms > 0 else 0.0
        return 1.0 - math.exp(-tau_ms / mean_tool_ms)

    def _cold_start_mean_tool_ms(self, predicted_tool_ms: float | None) -> float:
        if predicted_tool_ms is not None and predicted_tool_ms > 0:
            return predicted_tool_ms
        if self.config.cold_start_mean_tool_ms is not None:
            return max(0.0, self.config.cold_start_mean_tool_ms)
        return max(0.0, self.config.default_ttl_ms)

    def _clamp_duration(self, duration: float) -> float:
        duration = max(self.config.min_ttl_ms, duration)
        if self.config.max_ttl_ms is not None:
            duration = min(self.config.max_ttl_ms, duration)
        return duration

    def refresh_ttl_states(
        self,
        segments: list[SegmentMeta],
        *,
        current_time_ms: float,
    ) -> list[SegmentMeta]:
        for segment in segments:
            if segment.task_tier == SegmentType.L2_DEAD:
                segment.ttl_state = TTLState.TTL_INVALID
                continue
            if not _ttl_enabled(segment):
                continue
            if segment.ttl_deadline is None:
                continue
            if current_time_ms >= segment.ttl_deadline:
                segment.ttl_state = TTLState.OFFLOAD_ELIGIBLE
            else:
                segment.ttl_state = TTLState.TTL_PROTECTED
        return segments

    def invalidate_on_reuse(
        self,
        program_state: ProgramState,
        segments: list[SegmentMeta],
        *,
        reused_segment_ids: set[str],
    ) -> list[SegmentMeta]:
        for segment in segments:
            if segment.segment_id not in reused_segment_ids:
                continue
            segment.ttl_epoch = program_state.bump_ttl_epoch(segment.segment_id)
            segment.ttl_state = TTLState.TTL_INVALID
            segment.ttl_start_time = None
            segment.ttl_duration = None
            segment.ttl_deadline = None
        return segments


@dataclass(frozen=True)
class NextUseEstimatorConfig:
    default_successor_eta_ms: float = 1000.0
    h2d_ms: float = 50.0
    safety_margin_ms: float = 10.0


class NextUseEstimator:
    """Predicts next-use and prefetch timing from DAG successor state."""

    def __init__(self, config: NextUseEstimatorConfig | None = None) -> None:
        self.config = config or NextUseEstimatorConfig()

    def estimate(
        self,
        program_state: ProgramState,
        segments: list[SegmentMeta],
        *,
        current_time_ms: float,
        node_eta_ms: dict[str, float] | None = None,
    ) -> list[SegmentMeta]:
        node_eta_ms = node_eta_ms or {}
        reachable = _reachable_successors(
            program_state.successors,
            program_state.active_node_id,
        )
        for segment in segments:
            if segment.task_tier == SegmentType.L2_DEAD or segment.reclaimable:
                segment.next_use_time = None
                segment.next_use_uncertain = False
                segment.prefetch_start = None
                continue
            if segment.task_tier == SegmentType.L0:
                segment.next_use_time = current_time_ms
                segment.next_use_uncertain = False
                segment.prefetch_start = None
                continue
            if program_state.workflow_phase == WorkflowPhase.DONE:
                segment.next_use_time = None
                segment.next_use_uncertain = False
                segment.prefetch_start = None
                continue
            node_id = segment.node_id
            if node_id is None:
                segment.next_use_time = None
                segment.next_use_uncertain = True
                segment.prefetch_start = None
                continue
            branch_state = program_state.branch_state.get(node_id)
            if branch_state in {"dag_dead", "branch_inactive"}:
                segment.next_use_time = None
                segment.next_use_uncertain = False
                segment.prefetch_start = None
                continue
            if node_id == program_state.active_node_id:
                segment.next_use_time = current_time_ms
                segment.next_use_uncertain = False
            elif node_id in reachable or branch_state in {"pending", "prefetched"}:
                eta = node_eta_ms.get(node_id, self.config.default_successor_eta_ms)
                segment.next_use_time = current_time_ms + eta
                segment.next_use_uncertain = False
            else:
                segment.next_use_time = None
                segment.next_use_uncertain = True
            segment.prefetch_start = self._prefetch_start(segment)
        return segments

    def _prefetch_start(self, segment: SegmentMeta) -> float | None:
        if segment.next_use_time is None:
            return None
        if segment.location != KVLocation.CPU:
            return None
        return max(
            0.0,
            segment.next_use_time
            - self.config.h2d_ms
            - self.config.safety_margin_ms,
        )


def _ttl_enabled(segment: SegmentMeta) -> bool:
    return segment.task_tier in {
        SegmentType.L1,
        SegmentType.L2_RESUME,
        SegmentType.L2_HISTORY,
    }


def _segment_token_count(segment: SegmentMeta) -> int:
    if segment.token_range is not None:
        start, end = segment.token_range
        return max(0, end - start)
    return max(1, len(segment.logical_block_ids))


def _reachable_successors(
    successors: dict[str, tuple[str, ...]],
    active_node_id: str | None,
) -> set[str]:
    if active_node_id is None:
        return set()
    seen: set[str] = set()
    queue: deque[str] = deque(successors.get(active_node_id, ()))
    while queue:
        node_id = queue.popleft()
        if node_id in seen:
            continue
        seen.add(node_id)
        queue.extend(successors.get(node_id, ()))
    return seen
