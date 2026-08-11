"""Continuum cost-TTL adapter for the current vLLM V1 scheduler."""

from __future__ import annotations

import itertools
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from vllm.v1.core.block_pool import (
    HardKVLease,
    HardKVLeaseEvent,
    HardKVLeaseLineage,
    HardKVLeaseRelease,
)
from vllm.v1.core.kv_cache_coordinator import UnitaryKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import (
    HardKVAdmissionCounterfactual,
    KVCacheBlocks,
)
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import RequestStatus

from offload.core.continuum_ttl import build_continuum_kv_params

_HARD_LEASE_DEPENDENCY_WAIT_CLASSES = frozenset(
    {"immediate_child_pending", "fanout_join_pending"}
)
CRITICALITY_BLIND_BUDGET_MATCHED_POLICY = (
    "selective_episode_v5_adaptive_headroom_criticality_blind"
)
CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY = (
    "selective_episode_v5_adaptive_headroom_criticality_blind_deficit_matched"
)
CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY = (
    "selective_episode_v5_adaptive_headroom_criticality_blind_capacity_matched"
)
CRITICALITY_BLIND_CAPACITY_TOLERANCE_BLOCKS = 2
_CRITICALITY_BLIND_POLICIES = frozenset(
    {
        CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
        CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
        CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
    }
)
HARD_ADMISSION_OVERLIMIT_RELEASE_ALL = "release_all"
HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX = "v5_ranked_prefix"
_HARD_ADMISSION_OVERLIMIT_POLICIES = frozenset(
    {
        HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
        HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX,
    }
)


def _validate_hard_lease_dependency_wait(
    wait_class: Any,
    deadline_mono: Any,
) -> tuple[str | None, float | None]:
    if wait_class is None:
        if deadline_mono is not None:
            raise ValueError(
                "hard lease dependency deadline requires a dependency wait class"
            )
        return None, None
    if (
        not isinstance(wait_class, str)
        or wait_class not in _HARD_LEASE_DEPENDENCY_WAIT_CLASSES
    ):
        raise ValueError("unsupported hard lease dependency wait class")
    if wait_class == "immediate_child_pending":
        if deadline_mono is not None:
            raise ValueError(
                "immediate-child dependency wait computes its deadline from "
                "the pending event"
            )
        return wait_class, None
    if deadline_mono is None:
        raise ValueError("fanout-join dependency wait requires an absolute deadline")
    if (
        isinstance(deadline_mono, bool)
        or not isinstance(deadline_mono, (int, float))
        or not math.isfinite(float(deadline_mono))
        or float(deadline_mono) <= 0.0
    ):
        raise ValueError(
            "hard lease dependency wait deadline must be finite and positive"
        )
    return wait_class, float(deadline_mono)


@dataclass(frozen=True)
class CurrentVLLMContinuumAdapter:
    """Translate version-neutral TTL decisions into current-vLLM metadata."""

    PREEMPTED_PRIORITY_BASE = -2_000_000_000
    TTL_RETURN_PRIORITY_BASE = -1_000_000_000

    block_size: int = 16

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")

    @staticmethod
    def program_priority(
        program_order: int,
        *,
        returning_pinned: bool = False,
        preempted: bool = False,
    ) -> int:
        """Encode Continuum's priority groups and program FCFS order."""

        if returning_pinned and preempted:
            raise ValueError("a request cannot enter two priority groups")
        base = (
            CurrentVLLMContinuumAdapter.PREEMPTED_PRIORITY_BASE
            if preempted
            else CurrentVLLMContinuumAdapter.TTL_RETURN_PRIORITY_BASE
            if returning_pinned
            else 0
        )
        return base + int(program_order)

    def build_kv_params(
        self,
        *,
        program_id: str,
        program_order: int,
        turn_index: int,
        total_turns: int,
        tool_name: str,
        ttl_ms: float,
        mode: str,
        prompt_tokens: int,
        pin_headroom_fraction: float = 0.0,
        trace_file: str | None = None,
        ttl_decision: dict[str, Any] | None = None,
        cpu_connector_enabled: bool = False,
        arrival_claim_enabled: bool = False,
        arrival_claim_max_ms: float = 1000.0,
        continuum_v6_mode_enabled: bool = False,
        continuum_program_priority_enabled: bool = False,
        hard_lease_enabled: bool = False,
        hard_lease_arrival_max_ms: float = 1000.0,
        hard_lease_logical_ttl_ms: float | None = None,
        hard_lease_event_time_enabled: bool = False,
        hard_lease_initial_continuation_state: str = "unresolved",
        hard_lease_initial_continuation_latched: bool = False,
        hard_lease_critical_path_weight: float = 0.0,
        hard_lease_dependency_wait_class: str | None = None,
        hard_lease_dependency_wait_deadline_mono: float | None = None,
        hard_admission_enabled: bool = False,
        hard_admission_policy: str = "observe_only",
        hard_admission_episode_min_attempts: int = 2,
        hard_admission_episode_min_blocked_ms: float = 0.0,
        hard_admission_subset_limit: int = 3,
        hard_admission_overlimit_policy: str = (
            HARD_ADMISSION_OVERLIMIT_RELEASE_ALL
        ),
        hard_admission_adaptive_headroom_max_extra_leases: int = 1,
        hard_admission_adaptive_headroom_max_extra_blocks: int = 128,
        hard_admission_adaptive_headroom_off_critical_non_confirmed_only: bool = (
            False
        ),
        run_id: str | None = None,
        phase: str = "p0b1",
    ) -> dict[str, Any]:
        if arrival_claim_enabled and arrival_claim_max_ms <= 0:
            raise ValueError("arrival_claim_max_ms must be positive")
        dependency_wait_class, dependency_wait_deadline_mono = (
            _validate_hard_lease_dependency_wait(
                hard_lease_dependency_wait_class,
                hard_lease_dependency_wait_deadline_mono,
            )
        )
        if not hard_lease_enabled and dependency_wait_class is not None:
            raise ValueError("hard lease dependency wait requires hard lease mode")
        hard_admission_enabled = bool(hard_admission_enabled or hard_lease_enabled)
        continuum_program_priority_enabled = bool(
            continuum_program_priority_enabled or continuum_v6_mode_enabled
        )
        if continuum_v6_mode_enabled:
            if cpu_connector_enabled:
                raise ValueError("Continuum v6 mode excludes the CPU connector")
            if hard_admission_enabled:
                raise ValueError("Continuum v6 mode excludes hard admission")
            if not arrival_claim_enabled:
                raise ValueError("Continuum v6 mode requires arrival claims")
            if (
                isinstance(program_order, bool)
                or not isinstance(program_order, int)
                or program_order < 0
            ):
                raise ValueError(
                    "Continuum v6 mode requires a non-negative program order"
                )
        if not hard_admission_enabled and hard_admission_policy != "observe_only":
            raise ValueError("hard admission policy requires hard admission mode")
        if hard_admission_enabled:
            if cpu_connector_enabled:
                raise ValueError("hard admission mode excludes the CPU connector")
            if arrival_claim_enabled:
                raise ValueError("hard admission mode excludes soft arrival claims")
            if hard_admission_policy not in (
                "observe_only",
                "observe_selective_v1",
                "revoke_all_on_flip_v1",
                "selective_episode_v1",
                "selective_episode_v2",
                "selective_episode_v3",
                "selective_episode_v4",
                "selective_episode_v5",
                "selective_episode_v5_adaptive_headroom",
                CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
            ):
                raise ValueError("unsupported hard admission policy")
            if (
                isinstance(hard_admission_episode_min_attempts, bool)
                or not isinstance(hard_admission_episode_min_attempts, int)
                or hard_admission_episode_min_attempts <= 0
            ):
                raise ValueError(
                    "hard admission episode attempts must be a positive integer"
                )
            if (
                isinstance(hard_admission_episode_min_blocked_ms, bool)
                or not isinstance(hard_admission_episode_min_blocked_ms, (int, float))
                or not math.isfinite(float(hard_admission_episode_min_blocked_ms))
                or float(hard_admission_episode_min_blocked_ms) < 0.0
            ):
                raise ValueError(
                    "hard admission episode blocked time must be non-negative"
                )
            if (
                isinstance(hard_admission_subset_limit, bool)
                or not isinstance(hard_admission_subset_limit, int)
                or not 1 <= hard_admission_subset_limit <= 8
            ):
                raise ValueError("hard admission subset limit must be in [1, 8]")
            if hard_admission_overlimit_policy not in (
                _HARD_ADMISSION_OVERLIMIT_POLICIES
            ):
                raise ValueError("unsupported hard admission over-limit policy")
            if (
                hard_admission_overlimit_policy
                == HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
                and hard_admission_policy
                != "selective_episode_v5_adaptive_headroom"
            ):
                raise ValueError(
                    "v5 ranked over-limit fallback requires the adaptive v5 policy"
                )
            if (
                isinstance(hard_admission_adaptive_headroom_max_extra_leases, bool)
                or not isinstance(
                    hard_admission_adaptive_headroom_max_extra_leases, int
                )
                or not 0
                <= hard_admission_adaptive_headroom_max_extra_leases
                <= hard_admission_subset_limit
            ):
                raise ValueError(
                    "adaptive headroom extra lease limit must be in [0, subset limit]"
                )
            if (
                isinstance(hard_admission_adaptive_headroom_max_extra_blocks, bool)
                or not isinstance(
                    hard_admission_adaptive_headroom_max_extra_blocks, int
                )
                or hard_admission_adaptive_headroom_max_extra_blocks < 0
            ):
                raise ValueError(
                    "adaptive headroom extra block limit must be non-negative"
                )
            if not isinstance(
                hard_admission_adaptive_headroom_off_critical_non_confirmed_only,
                bool,
            ):
                raise ValueError(
                    "adaptive headroom extra eligibility flag must be boolean"
                )
            if (
                not isinstance(run_id, str)
                or not run_id
                or not isinstance(phase, str)
                or not phase
                or not isinstance(trace_file, str)
                or not trace_file
            ):
                raise ValueError(
                    "hard admission mode requires run_id, phase, and trace_file"
                )
        if hard_lease_enabled:
            if hard_lease_arrival_max_ms <= 0 or not math.isfinite(
                hard_lease_arrival_max_ms
            ):
                raise ValueError("hard_lease_arrival_max_ms must be positive")
            if ttl_ms <= 0 or not math.isfinite(ttl_ms):
                raise ValueError("hard lease mode requires a positive ttl_ms")
            if hard_lease_logical_ttl_ms is None:
                hard_lease_logical_ttl_ms = float(ttl_ms)
            if (
                isinstance(hard_lease_logical_ttl_ms, bool)
                or not isinstance(hard_lease_logical_ttl_ms, (int, float))
                or not math.isfinite(float(hard_lease_logical_ttl_ms))
                or float(hard_lease_logical_ttl_ms) <= 0.0
                or float(hard_lease_logical_ttl_ms) > float(ttl_ms)
            ):
                raise ValueError(
                    "hard lease logical TTL must be positive and no larger "
                    "than the physical TTL"
                )
            if (
                isinstance(hard_lease_critical_path_weight, bool)
                or not isinstance(hard_lease_critical_path_weight, (int, float))
                or not math.isfinite(float(hard_lease_critical_path_weight))
                or float(hard_lease_critical_path_weight) < 0.0
            ):
                raise ValueError(
                    "hard lease critical-path weight must be finite and non-negative"
                )
            if hard_lease_initial_continuation_state not in {
                "unresolved",
                "critical_pending",
            }:
                raise ValueError(
                    "hard lease initial continuation state must be unresolved "
                    "or critical_pending"
                )
            if not isinstance(hard_lease_initial_continuation_latched, bool):
                raise ValueError(
                    "hard lease initial continuation latch must be boolean"
                )
            if hard_lease_initial_continuation_latched and (
                hard_lease_initial_continuation_state != "critical_pending"
                or not hard_lease_event_time_enabled
            ):
                raise ValueError(
                    "hard lease initial continuation latch requires "
                    "critical_pending event-time mode"
                )
        elif hard_lease_event_time_enabled:
            raise ValueError("hard lease event-time mode requires hard lease mode")
        params = build_continuum_kv_params(
            program_id=program_id,
            program_order=program_order,
            turn_index=turn_index,
            total_turns=total_turns,
            tool_name=tool_name,
            ttl_ms=ttl_ms,
            mode=mode,
            pin_headroom_fraction=pin_headroom_fraction,
            trace_file=trace_file,
            ttl_decision=ttl_decision,
        )
        full_prompt_blocks = max(0, int(prompt_tokens) // self.block_size)
        if hard_lease_enabled and full_prompt_blocks == 0:
            raise ValueError("hard lease mode requires at least one full prompt block")
        protection_enabled = (
            float(ttl_ms) > 0
            and full_prompt_blocks > 0
            and not params["continuum_last_turn"]
        )
        segment_id = f"continuum:{program_id}:turn-{turn_index}:prompt"
        intents: list[dict[str, Any]] = []
        if protection_enabled:
            intents.append(
                {
                    "action": (
                        "keep_gpu_hard_leased"
                        if hard_lease_enabled
                        else "keep_gpu_protected"
                    ),
                    "segment_id": segment_id,
                    "logical_block_ids": list(range(full_prompt_blocks)),
                }
            )
        if cpu_connector_enabled and full_prompt_blocks > 0:
            intents.append(
                {
                    "action": "offload_request",
                    "segment_id": segment_id,
                    "logical_block_ids": list(range(full_prompt_blocks)),
                }
            )
        params.update(
            {
                "continuum_adapter": "current_vllm_v1",
                "continuum_cpu_connector_enabled": bool(cpu_connector_enabled),
                "continuum_arrival_claim_enabled": bool(arrival_claim_enabled),
                "continuum_arrival_claim_max_ms": float(arrival_claim_max_ms),
                "continuum_v6_mode_enabled": bool(continuum_v6_mode_enabled),
                "continuum_program_priority_enabled": (
                    continuum_program_priority_enabled
                ),
                "continuum_hard_lease_enabled": bool(hard_lease_enabled),
                "continuum_hard_lease_arrival_max_ms": float(hard_lease_arrival_max_ms),
                "continuum_hard_lease_logical_ttl_ms": (
                    float(hard_lease_logical_ttl_ms)
                    if hard_lease_logical_ttl_ms is not None
                    else None
                ),
                "continuum_hard_lease_event_time_enabled": bool(
                    hard_lease_event_time_enabled
                ),
                "continuum_hard_lease_initial_continuation_state": (
                    hard_lease_initial_continuation_state
                ),
                "continuum_hard_lease_initial_continuation_latched": bool(
                    hard_lease_initial_continuation_latched
                ),
                "continuum_hard_lease_critical_path_weight": float(
                    hard_lease_critical_path_weight
                ),
                "continuum_hard_lease_dependency_wait_class": (dependency_wait_class),
                "continuum_hard_lease_dependency_wait_deadline_mono": (
                    dependency_wait_deadline_mono
                ),
                "continuum_hard_admission_enabled": hard_admission_enabled,
                "continuum_hard_admission_policy": hard_admission_policy,
                "continuum_hard_admission_episode_min_attempts": int(
                    hard_admission_episode_min_attempts
                ),
                "continuum_hard_admission_episode_min_blocked_ms": float(
                    hard_admission_episode_min_blocked_ms
                ),
                "continuum_hard_admission_subset_limit": int(
                    hard_admission_subset_limit
                ),
                "continuum_hard_admission_overlimit_policy": (
                    hard_admission_overlimit_policy
                ),
                "continuum_hard_admission_adaptive_headroom_max_extra_leases": int(
                    hard_admission_adaptive_headroom_max_extra_leases
                ),
                "continuum_hard_admission_adaptive_headroom_max_extra_blocks": int(
                    hard_admission_adaptive_headroom_max_extra_blocks
                ),
                (
                    "continuum_hard_admission_adaptive_headroom_"
                    "off_critical_non_confirmed_only"
                ): bool(
                    hard_admission_adaptive_headroom_off_critical_non_confirmed_only
                ),
                "continuum_hard_lease_scope": (
                    "unitary_full_attention_decoder_v1"
                    if hard_admission_enabled
                    else None
                ),
                "kv_policy_scope": (
                    "hard_lease_only"
                    if hard_lease_enabled
                    else "hard_admission_only"
                    if hard_admission_enabled
                    else "full"
                    if cpu_connector_enabled
                    else "ttl_only"
                ),
                "kv_segments": [
                    {
                        "segment_id": segment_id,
                        "logical_block_range": [0, full_prompt_blocks],
                        "task_tier": "l0" if protection_enabled else "l1",
                        "ttl_state": (
                            "hard_leased"
                            if protection_enabled and hard_lease_enabled
                            else "ttl_protected"
                            if protection_enabled
                            else "ttl_invalid"
                        ),
                        "ttl_duration": max(0.0, float(ttl_ms)),
                    }
                ],
                "kv_policy_intents": intents,
            }
        )
        if cpu_connector_enabled:
            params.update(
                {
                    "max_offload_tokens": full_prompt_blocks * self.block_size,
                    "evict_after_store_complete": False,
                    "offload_trace_file": trace_file,
                    "offload_trace_id": (
                        f"continuum:{mode}:{program_id}:turn-{turn_index}"
                    ),
                    "offload_tier_namespace": f"continuum:{mode}",
                }
            )
        if hard_admission_enabled:
            trace_id = f"continuum:{mode}:{program_id}:turn-{turn_index}"
            params.update(
                {
                    "continuum_workflow_id": program_id,
                    "offload_workflow_id": program_id,
                    "offload_run_id": run_id,
                    "offload_phase": phase,
                    "offload_trace_file": trace_file,
                    "offload_trace_id": trace_id,
                    "offload_lifecycle_accounting": False,
                }
            )
        return params


@dataclass(frozen=True)
class ContinuumHardLeaseEventBatch:
    """One scheduler-owned drain in canonical and exact-lease views."""

    events: tuple[HardKVLeaseEvent, ...]
    lease_groups: tuple[tuple[str, tuple[HardKVLeaseEvent, ...]], ...]


@dataclass(frozen=True)
class ContinuumHardPolicyFailure:
    """Bounded first-failure evidence for one invalid hard-policy run."""

    request_id: str
    stage: str
    error_type: str
    error_message: str


@dataclass(frozen=True)
class ContinuumV6PressureVictim:
    """One exact soft-protection generation released by v6 pressure control."""

    physical_slot: int
    allocation_generation: int
    logical_block_id: int


@dataclass(frozen=True)
class ContinuumV6PressureAction:
    """One owner release applied for a pressure-blocked v6 target."""

    action_id: str
    action: str
    reason: str
    decision_time: float
    target_request_id: str
    target_program_id: str
    required_free_blocks: int
    available_blocks_before: int
    available_blocks_after: int
    released_owner_request_id: str
    released_owner_program_id: str
    released_protection_count: int
    capacity_gain_blocks: int
    victims: tuple[ContinuumV6PressureVictim, ...]


@dataclass(frozen=True)
class ContinuumHardAdmissionProbe:
    """Immutable input and result from one live waiting-allocation boundary."""

    attempt_id: str
    request_id: str
    scheduler_step: int
    decision_time: float
    selection_scope: str
    lease_ids: tuple[str, ...]
    token_budget: int
    num_new_local_computed_tokens: int
    num_new_tokens: int
    prefix_hit_generations: tuple[tuple[int, int], ...]
    episode_id: str
    episode_attempt_index: int
    episode_start_time: float
    episode_blocked_ms: float
    waiting_queue_depth: int
    required_reclaim_blocks: int
    probe_duration_ns: int
    subset_enumeration_complete: bool
    subset_counterfactuals: tuple[ContinuumHardAdmissionSubset, ...]
    selected_subset_lease_ids: tuple[str, ...]
    legacy_selected_subset_lease_ids: tuple[str, ...]
    ttl_value_selected_subset_lease_ids: tuple[str, ...]
    critical_path_selected_subset_lease_ids: tuple[str, ...]
    expected_loss_selected_subset_lease_ids: tuple[str, ...]
    adaptive_headroom_selected_subset_lease_ids: tuple[str, ...]
    adaptive_headroom_extra_lease_ids: tuple[str, ...]
    adaptive_headroom_extra_reclaimable_blocks: int
    criticality_aware_shadow_subset_lease_ids: tuple[str, ...]
    criticality_aware_shadow_reclaimable_blocks: int
    criticality_blind_budget_matched_subset_lease_ids: tuple[str, ...]
    criticality_blind_budget_matched_reclaimable_blocks: int
    criticality_blind_budget_matched_candidate_count: int
    criticality_blind_budget_match: bool
    criticality_blind_deficit_match: bool
    criticality_blind_capacity_match: bool
    criticality_blind_capacity_tolerance_blocks: int
    criticality_blind_capacity_block_delta: int
    criticality_blind_alternative_candidate_count: int
    criticality_blind_forced_alternative: bool
    criticality_blind_critical_tuple_contrast: bool
    criticality_blind_matching_contract: str | None
    criticality_blind_victim_contrast: bool
    counterfactual: HardKVAdmissionCounterfactual
    revocation_policy: str
    overlimit_policy: str
    revocation_applied: bool
    progress_fallback_applied: bool
    ranked_fallback_applied: bool
    ranked_fallback_order: tuple[str, ...]
    ranked_fallback_evaluations: int
    release_overshoot_blocks: int
    revoked_lease_ids: tuple[str, ...]
    revoked_marginal_reclaimable_blocks: int


@dataclass(frozen=True)
class ContinuumHardAdmissionSubset:
    """One exact release subset and its critical-path loss proxies."""

    lease_ids: tuple[str, ...]
    arrived_lease_count: int
    confirmed_pending_lease_count: int
    critical_pending_lease_count: int
    critical_path_weight: float
    retained_tokens: int
    logical_ttl_token_ms: float | None
    remaining_horizon_token_ms: float | None
    counterfactual: HardKVAdmissionCounterfactual


@dataclass(frozen=True)
class ContinuumHardAdmissionObservation:
    """One live counterfactual paired with its real allocation outcome."""

    probe: ContinuumHardAdmissionProbe
    actual_outcome: str
    prediction_consistent: bool


class CurrentVLLMContinuumScheduler(Scheduler):
    """Current-vLLM bridge for program FCFS and TTL result telemetry."""

    DEFAULT_HARD_ADMISSION_OBSERVATION_LIMIT = 16384
    DEFAULT_CONTINUUM_V6_PRESSURE_ACTION_LIMIT = 16384

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        hard_retention_limit = kwargs.pop(
            "continuum_hard_retention_limit",
            4096,
        )
        hard_admission_observation_limit = kwargs.pop(
            "continuum_hard_admission_observation_limit",
            self.DEFAULT_HARD_ADMISSION_OBSERVATION_LIMIT,
        )
        continuum_v6_pressure_action_limit = kwargs.pop(
            "continuum_v6_pressure_action_limit",
            self.DEFAULT_CONTINUUM_V6_PRESSURE_ACTION_LIMIT,
        )
        if (
            isinstance(hard_retention_limit, bool)
            or not isinstance(hard_retention_limit, int)
            or hard_retention_limit <= 0
        ):
            raise ValueError(
                "continuum_hard_retention_limit must be a positive integer"
            )
        if (
            isinstance(hard_admission_observation_limit, bool)
            or not isinstance(hard_admission_observation_limit, int)
            or hard_admission_observation_limit <= 0
        ):
            raise ValueError(
                "continuum_hard_admission_observation_limit must be a positive integer"
            )
        if (
            isinstance(continuum_v6_pressure_action_limit, bool)
            or not isinstance(continuum_v6_pressure_action_limit, int)
            or continuum_v6_pressure_action_limit <= 0
        ):
            raise ValueError(
                "continuum_v6_pressure_action_limit must be a positive integer"
            )
        super().__init__(*args, **kwargs)
        self._initialize_continuum_state(
            hard_retention_limit,
            hard_admission_observation_limit,
            continuum_v6_pressure_action_limit,
        )

    def _initialize_continuum_state(
        self,
        hard_retention_limit: int,
        hard_admission_observation_limit: int = 16384,
        continuum_v6_pressure_action_limit: int = 16384,
    ) -> None:
        """Initialize adapter-owned bounded scheduler state."""

        self._continuum_arrivals: dict[str, float] = {}
        self._continuum_request_state: dict[str, dict[str, Any]] = {}
        self._continuum_program_retention: dict[str, dict[str, Any]] = {}
        self._continuum_hard_retention: dict[
            tuple[str, str, str, int], dict[str, Any]
        ] = {}
        self._continuum_hard_recovery_lease_ids: set[str] = set()
        self._continuum_hard_retention_limit = hard_retention_limit
        self._continuum_hard_admission_observation_limit = (
            hard_admission_observation_limit
        )
        self._continuum_v6_pressure_action_limit = continuum_v6_pressure_action_limit
        self._continuum_hard_first_failure: ContinuumHardPolicyFailure | None = None
        self._continuum_hard_admission_sequence = 0
        self._continuum_hard_admission_episode_sequence = 0
        self._continuum_hard_admission_episodes: dict[str, dict[str, Any]] = {}
        self._continuum_hard_admission_observations: list[
            ContinuumHardAdmissionObservation
        ] = []
        self._continuum_hard_last_admission_flip: dict[str, Any] | None = None
        self._continuum_v6_pressure_action_sequence = 0
        self._continuum_v6_pressure_actions: deque[ContinuumV6PressureAction] = deque(
            maxlen=continuum_v6_pressure_action_limit
        )
        self._continuum_schedule_decision_time: float | None = None
        self.continuum_stats: dict[str, int | float] = {
            "pin_events": 0,
            "reuse_unpins": 0,
            "expired_unpins": 0,
            "forced_unpins": 0,
            "pinned_block_ms": 0.0,
            "reuse_pinned_block_ms": 0.0,
            "expired_pinned_block_ms": 0.0,
            "forced_pinned_block_ms": 0.0,
            "retained_block_ms": 0.0,
            "hard_retained_block_ms": 0.0,
            "soft_retained_block_ms": 0.0,
            "hard_acquired_leases": 0,
            "hard_renewed_leases": 0,
            "hard_expired_leases": 0,
            "hard_admission_releases": 0,
            "hard_cancel_releases": 0,
            "hard_stale_retention_prunes": 0,
            "hard_events_drained": 0,
            "hard_policy_failures": 0,
            "hard_admission_probes": 0,
            "hard_admission_observations": 0,
            "hard_admission_prediction_mismatches": 0,
            "hard_admission_flips": 0,
            "hard_admission_actual_kv_blocked": 0,
            "hard_admission_flip_actual_kv_blocked": 0,
            "hard_admission_marginal_reclaimable_blocks": 0,
            "hard_admission_candidate_overlap_blocks": 0,
            "hard_admission_effective_capacity_gain_blocks": 0,
            "hard_admission_action_events": 0,
            "hard_admission_action_leases": 0,
            "hard_admission_action_reclaimed_blocks": 0,
            "hard_admission_progress_fallback_events": 0,
            "hard_admission_ranked_fallback_events": 0,
            "hard_admission_ranked_fallback_leases": 0,
            "hard_admission_ranked_fallback_reclaimed_blocks": 0,
            "hard_admission_ranked_fallback_evaluations": 0,
            "hard_admission_ranked_fallback_overshoot_blocks": 0,
            "hard_admission_adaptive_headroom_events": 0,
            "hard_admission_adaptive_headroom_extra_leases": 0,
            "hard_admission_adaptive_headroom_extra_blocks": 0,
            "hard_admission_criticality_blind_actions": 0,
            "hard_admission_criticality_blind_victim_contrasts": 0,
            "hard_admission_criticality_blind_no_contrasts": 0,
            "hard_admission_criticality_blind_matched_candidates": 0,
            "hard_admission_flip_admitted_after_revocation": 0,
            "hard_admission_subset_counterfactuals": 0,
            "hard_admission_probe_duration_ns": 0,
            "hard_admission_episodes": 0,
            "hard_arrival_event_on_time": 0,
            "hard_arrival_event_latched": 0,
            "hard_arrival_event_late": 0,
            "hard_logical_late_releases": 0,
            "hard_continuation_pending_updates": 0,
            "hard_continuation_critical_pending_updates": 0,
            "hard_continuation_pending_late_updates": 0,
            "hard_continuation_terminal_updates": 0,
            "hard_continuation_state_missing": 0,
            "continuum_v6_requests": 0,
            "continuum_v6_priority_arrivals": 0,
            "continuum_v6_preempted_priority_events": 0,
            "continuum_v6_pressure_checks": 0,
            "continuum_v6_pressure_events": 0,
            "continuum_v6_pressure_victims": 0,
            "continuum_v6_pressure_released_protections": 0,
            "continuum_v6_pressure_capacity_blocks": 0,
            "continuum_v6_pressure_unresolved_events": 0,
            "continuum_v6_pressure_actions_dropped": 0,
            "continuum_v6_pressure_actions_drained": 0,
            "continuum_priority_arrivals": 0,
            "continuum_preempted_priority_events": 0,
            "schedule_steps": 0,
            "schedule_active_sequences_sum": 0,
            "schedule_active_sequences_max": 0,
            "schedule_active_sequence_occupancy_sum": 0.0,
            "schedule_scheduled_sequences_sum": 0,
            "schedule_scheduled_sequences_max": 0,
            "schedule_batch_tokens_sum": 0,
            "schedule_batch_tokens_max": 0,
            "schedule_batch_token_occupancy_sum": 0.0,
        }

    @staticmethod
    def _continuum_params(request: Any) -> dict[str, Any] | None:
        params = getattr(request, "kv_transfer_params", None)
        if not isinstance(params, dict) or not params.get("continuum_enabled"):
            return None
        if params.get("continuum_adapter") != "current_vllm_v1":
            return None
        return params

    @staticmethod
    def _continuum_v6_enabled(params: dict[str, Any]) -> bool:
        return params.get("continuum_v6_mode_enabled") is True

    @staticmethod
    def _continuum_program_priority_enabled(params: dict[str, Any]) -> bool:
        return params.get("continuum_program_priority_enabled") is True

    def _validate_continuum_v6_configuration(
        self,
        params: dict[str, Any],
    ) -> None:
        if self.policy != SchedulingPolicy.PRIORITY:
            raise ValueError("Continuum v6 mode requires priority scheduling")
        if params.get("continuum_arrival_claim_enabled") is not True:
            raise ValueError("Continuum v6 mode requires arrival claims")
        if params.get("continuum_cpu_connector_enabled") is True:
            raise ValueError("Continuum v6 mode excludes the CPU connector")
        if self._hard_admission_enabled(params):
            raise ValueError("Continuum v6 mode excludes hard admission")
        program_order = params.get("continuum_program_order")
        if (
            isinstance(program_order, bool)
            or not isinstance(program_order, int)
            or program_order < 0
        ):
            raise ValueError("Continuum v6 mode requires a non-negative program order")

    def add_request(self, request: Any) -> None:
        now = time.monotonic()
        self._expire_continuum_hard_leases(now)
        params = self._continuum_params(request)
        hard_enabled = params is not None and self._hard_lease_enabled(params)
        hard_admission_enabled = params is not None and self._hard_admission_enabled(
            params
        )
        if params is not None:
            if request.request_id in self._continuum_request_state:
                raise ValueError(
                    f"duplicate Continuum request ID: {request.request_id}"
                )
            if hard_admission_enabled:
                self._validate_hard_admission_configuration(request, params)
            if hard_enabled:
                self._validate_hard_request_configuration(request, params)
            continuum_v6_enabled = self._continuum_v6_enabled(params)
            if continuum_v6_enabled:
                self._validate_continuum_v6_configuration(params)
                self.continuum_stats["continuum_v6_requests"] += 1
            priority_enabled = self._continuum_program_priority_enabled(params)
            if priority_enabled and self.policy != SchedulingPolicy.PRIORITY:
                raise ValueError(
                    "Continuum program priority requires priority scheduling"
                )
            program_order = int(params.get("continuum_program_order", request.priority))
            request.priority = CurrentVLLMContinuumAdapter.program_priority(
                program_order
            )
            program_id = str(params["continuum_program_id"])
            hard_prior_key = None
            hard_prior_lease_id = None
            hard_prior_released = False
            arrival_event_status: dict[str, Any] | None = None
            if hard_enabled:
                hard_prior_key, prior = self._hard_prior_for_arrival(params)
                if hard_prior_key is not None and any(
                    state.get("hard_prior_key") == hard_prior_key
                    for state in self._continuum_request_state.values()
                ):
                    raise RuntimeError(
                        f"hard lease child edge is already active: {hard_prior_key}"
                    )
                if prior is not None:
                    assert hard_prior_key is not None
                    arrival_event_status = self._hard_arrival_event_status(
                        prior,
                        params,
                        scheduler_arrival_mono=now,
                    )
                    if arrival_event_status["eligible"]:
                        renewed = self._renew_hard_prior(
                            prior,
                            params=params,
                            now=now,
                        )
                        hard_prior_lease_id = renewed.lease_id
                        if arrival_event_status["mode"] == ("client_submit_event_time"):
                            self.continuum_stats["hard_arrival_event_on_time"] += 1
                        elif arrival_event_status["mode"] == (
                            "continuation_state_latch"
                        ):
                            self.continuum_stats["hard_arrival_event_latched"] += 1
                    else:
                        release = (
                            self.kv_cache_manager.block_pool.release_hard_kv_lease(
                                str(prior["lease_id"]),
                                reason="logical_deadline_missed",
                                now=now,
                            )
                        )
                        if release.released_lease_ids != (str(prior["lease_id"]),):
                            raise RuntimeError(
                                "late arrival did not release its exact hard lease"
                            )
                        hard_prior_released = True
                        self._account_retention_record(prior, now=now)
                        self.continuum_stats["hard_arrival_event_late"] += 1
                        self.continuum_stats["hard_logical_late_releases"] += 1
                    self._continuum_hard_retention.pop(hard_prior_key)
                claimed_blocks = 0
            else:
                prior = self._continuum_program_retention.pop(program_id, None)
                claimed_blocks = self._claim_prior_on_arrival(
                    params=params,
                    prior=prior,
                    now=now,
                )
            returning_protected = claimed_blocks > 0 or isinstance(
                hard_prior_lease_id,
                str,
            )
            if priority_enabled and returning_protected:
                request.priority = CurrentVLLMContinuumAdapter.program_priority(
                    program_order,
                    returning_pinned=True,
                )
                self.continuum_stats["continuum_priority_arrivals"] += 1
                if continuum_v6_enabled:
                    self.continuum_stats["continuum_v6_priority_arrivals"] += 1
            self._continuum_arrivals[request.request_id] = now
            self._continuum_request_state[request.request_id] = {
                "program_id": program_id,
                "program_order": program_order,
                "continuum_v6_mode_enabled": continuum_v6_enabled,
                "turn_index": int(params.get("continuum_turn_index", 0)),
                "arrival_mono": now,
                "scheduler_add_request_mono": now,
                "prior_retention": prior,
                "initial_cached_tokens": 0,
                "arrival_claimed_blocks": claimed_blocks,
                "arrival_claim_released_blocks": 0,
                "hard_prior_key": hard_prior_key,
                "hard_prior_lease_id": hard_prior_lease_id,
                "hard_prior_released": hard_prior_released,
                "hard_prior_arrival_event": arrival_event_status,
                "hard_enabled": hard_enabled,
                "first_admission_seen": False,
                "kv_blocked_before_first_admission": False,
            }
        try:
            super().add_request(request)
        except BaseException:
            if params is not None:
                state = self._continuum_request_state.get(request.request_id, {})
                cleanup_now = time.monotonic()
                try:
                    self._release_arrival_claim(
                        state,
                        reason="arrival_add_failed",
                        now=cleanup_now,
                    )
                    self._release_hard_prior(
                        state,
                        reason="arrival_add_failed",
                        now=cleanup_now,
                    )
                except Exception as exc:
                    if hard_enabled:
                        self._record_hard_policy_failure(
                            request,
                            stage="arrival_add_rollback",
                            error=exc,
                        )
                if not isinstance(state.get("hard_prior_lease_id"), str):
                    self._continuum_request_state.pop(request.request_id, None)
                    self._continuum_arrivals.pop(request.request_id, None)
            raise

    def schedule(self, throttle_prefills: bool = False):
        decision_now = time.monotonic()
        self._expire_continuum_hard_leases(decision_now)
        self._continuum_schedule_decision_time = decision_now
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self._continuum_schedule_decision_time = None
        now = time.monotonic()
        active_sequences = len(self.running)
        scheduled_sequences = len(output.num_scheduled_tokens)
        batch_tokens = int(output.total_num_scheduled_tokens)
        self.continuum_stats["schedule_steps"] += 1
        self.continuum_stats["schedule_active_sequences_sum"] += active_sequences
        self.continuum_stats["schedule_active_sequences_max"] = max(
            int(self.continuum_stats["schedule_active_sequences_max"]),
            active_sequences,
        )
        self.continuum_stats["schedule_active_sequence_occupancy_sum"] += (
            active_sequences / self.max_num_running_reqs
        )
        self.continuum_stats["schedule_scheduled_sequences_sum"] += scheduled_sequences
        self.continuum_stats["schedule_scheduled_sequences_max"] = max(
            int(self.continuum_stats["schedule_scheduled_sequences_max"]),
            scheduled_sequences,
        )
        self.continuum_stats["schedule_batch_tokens_sum"] += batch_tokens
        self.continuum_stats["schedule_batch_tokens_max"] = max(
            int(self.continuum_stats["schedule_batch_tokens_max"]),
            batch_tokens,
        )
        self.continuum_stats["schedule_batch_token_occupancy_sum"] += (
            batch_tokens / self.max_num_scheduled_tokens
        )
        for scheduled in output.scheduled_new_reqs:
            self._continuum_hard_admission_episodes.pop(scheduled.req_id, None)
            state = self._continuum_request_state.get(scheduled.req_id)
            if state is None:
                continue
            state["initial_cached_tokens"] = int(scheduled.num_computed_tokens)
            arrival = self._continuum_arrivals.pop(scheduled.req_id, now)
            state["queue_wait_ms"] = max(0.0, (now - arrival) * 1000.0)
            state["first_admission_seen"] = True
            try:
                state["arrival_claim_released_blocks"] = self._release_arrival_claim(
                    state,
                    reason="arrival_admitted",
                    now=now,
                )
                released = self._release_hard_prior(
                    state,
                    reason="arrival_admitted",
                    now=now,
                )
                if released:
                    self.continuum_stats["hard_admission_releases"] += 1
            except Exception as exc:
                if not state.get("hard_enabled"):
                    raise
                self._record_hard_policy_failure(
                    scheduled.req_id,
                    stage="post_admission_release",
                    error=exc,
                )
        return output

    def _preempt_request(self, request: Any, timestamp: float) -> None:
        params = self._continuum_params(request)
        priority_enabled = (
            params is not None and self._continuum_program_priority_enabled(params)
        )
        continuum_v6_enabled = params is not None and self._continuum_v6_enabled(params)
        original_priority = request.priority
        if priority_enabled:
            request.priority = CurrentVLLMContinuumAdapter.program_priority(
                int(params["continuum_program_order"]),
                preempted=True,
            )
        try:
            super()._preempt_request(request, timestamp)
        except BaseException:
            request.priority = original_priority
            raise
        if priority_enabled:
            self.continuum_stats["continuum_preempted_priority_events"] += 1
            if continuum_v6_enabled:
                self.continuum_stats["continuum_v6_preempted_priority_events"] += 1

    def _free_request(
        self,
        request: Any,
        delay_free_blocks: bool = False,
    ) -> dict[str, Any] | None:
        params = self._continuum_params(request)
        hard_enabled = params is not None and self._hard_lease_enabled(params)
        if hard_enabled and getattr(
            request,
            "_continuum_hard_free_processed",
            False,
        ):
            stored = getattr(request, "_continuum_hard_free_result", None)
            return dict(stored) if isinstance(stored, dict) else stored
        now = time.monotonic()
        self._continuum_hard_admission_episodes.pop(str(request.request_id), None)
        hard_failure: ContinuumHardPolicyFailure | None = None
        try:
            self._expire_continuum_hard_leases(now)
        except Exception as exc:
            hard_failure = self._record_hard_policy_failure(
                request,
                stage="expiry_boundary",
                error=exc,
            )
        state = self._continuum_request_state.get(request.request_id, {})
        self._continuum_arrivals.pop(request.request_id, None)
        prior = state.get("prior_retention")
        prior_hard_released = False
        prior_outcome = "first_turn"
        prior_release = None
        hard_lease = None
        hard_retention_key = None
        hard_retention_committed = False
        if hard_enabled:
            if hard_failure is None:
                try:
                    prior_hard_released = self._release_hard_prior(
                        state,
                        reason="continuation_finished_before_admission",
                        now=now,
                    )
                    if prior_hard_released:
                        self.continuum_stats["hard_cancel_releases"] += 1
                    if int(state.get("turn_index", 0)) > 0:
                        prior_outcome, prior_release = self._settle_prior_retention(
                            prior,
                            arrival_mono=float(state.get("arrival_mono", now)),
                            initial_cached_tokens=int(
                                state.get("initial_cached_tokens", 0)
                            ),
                        )
                    if self._hard_completion_is_eligible(request, params):
                        hard_retention_key = self._hard_retention_key(
                            params,
                            expected_child_turn=(
                                int(params["continuum_turn_index"]) + 1
                            ),
                        )
                        self._preflight_hard_retention_insert(hard_retention_key)
                        hard_lease = self._acquire_hard_lease(
                            request,
                            params=params,
                            now=now,
                        )
                        self._continuum_hard_recovery_lease_ids.add(hard_lease.lease_id)
                        self._continuum_hard_retention[hard_retention_key] = (
                            self._hard_retention_record(
                                request,
                                params=params,
                                lease=hard_lease,
                            )
                        )
                        self._continuum_hard_recovery_lease_ids.discard(
                            hard_lease.lease_id
                        )
                        hard_retention_committed = True
                except Exception as exc:
                    if hard_lease is not None:
                        self._rollback_new_hard_lease(
                            hard_lease,
                            hard_retention_key,
                            reason="source_prepare_failed",
                        )
                        hard_lease = None
                        hard_retention_committed = False
                    hard_failure = self._record_hard_policy_failure(
                        request,
                        stage="source_retention_prepare",
                        error=exc,
                    )
        else:
            prior_hard_released = self._release_hard_prior(
                state,
                reason="continuation_finished_before_admission",
                now=now,
            )
            if prior_hard_released:
                self.continuum_stats["hard_cancel_releases"] += 1
            if int(state.get("turn_index", 0)) > 0:
                prior_outcome, prior_release = self._settle_prior_retention(
                    prior,
                    arrival_mono=float(state.get("arrival_mono", now)),
                    initial_cached_tokens=int(state.get("initial_cached_tokens", 0)),
                )
        try:
            result = super()._free_request(
                request,
                delay_free_blocks=delay_free_blocks,
            )
        except BaseException:
            if hard_lease is not None:
                self._rollback_new_hard_lease(
                    hard_lease,
                    hard_retention_key,
                    reason="source_free_failed",
                )
            if not isinstance(state.get("hard_prior_lease_id"), str):
                self._continuum_request_state.pop(request.request_id, None)
            raise
        if params is None:
            self._continuum_request_state.pop(request.request_id, None)
            return result
        ttl_ms = float(params.get("continuum_ttl_ms", 0.0))
        if hard_lease is not None:
            assert hard_retention_key is not None and hard_retention_committed
            self.continuum_stats["hard_acquired_leases"] += 1
        elif (
            not hard_enabled
            and ttl_ms > 0
            and not bool(params.get("continuum_last_turn", False))
        ):
            block_count = self._protected_block_count(params)
            self._continuum_program_retention[str(params["continuum_program_id"])] = {
                "kind": "soft",
                "start_mono": now,
                "deadline_mono": now + ttl_ms / 1000.0,
                "block_count": block_count,
                "retained_tokens": block_count * self.block_size,
                "turn_index": int(params.get("continuum_turn_index", 0)),
                "owner_request_id": str(request.request_id),
                "program_order": int(params.get("continuum_program_order", 0)),
                "continuum_v6_mode_enabled": self._continuum_v6_enabled(params),
            }
            self.continuum_stats["pin_events"] += 1
        if not isinstance(state.get("hard_prior_lease_id"), str):
            self._continuum_request_state.pop(request.request_id, None)
        try:
            payload = dict(result or {})
            payload.update(
                {
                    "continuum_adapter": "current_vllm_v1",
                    "continuum_scheduler_request_id": str(request.request_id),
                    "continuum_ttl_ms": ttl_ms,
                    "continuum_program_id": params.get("continuum_program_id"),
                    "continuum_turn_index": int(params.get("continuum_turn_index", 0)),
                    "continuum_retention_snapshot": (
                        self.kv_cache_manager.block_pool.get_ttl_retention_snapshot()
                    ),
                    "continuum_hard_retention_snapshot": (
                        self._hard_retention_snapshot()
                    ),
                    "continuum_queue_wait_ms": float(state.get("queue_wait_ms", 0.0)),
                    "continuum_scheduler_add_request_mono": float(
                        state.get("scheduler_add_request_mono", 0.0)
                    ),
                    "continuum_hard_prior_arrival_event": state.get(
                        "hard_prior_arrival_event"
                    ),
                    "continuum_initial_queue_wait_ms": float(
                        state.get("queue_wait_ms", 0.0)
                    ),
                    "continuum_kv_blocked_before_first_admission": bool(
                        state.get("kv_blocked_before_first_admission", False)
                    ),
                    "continuum_arrival_claimed_blocks": int(
                        state.get("arrival_claimed_blocks", 0)
                    ),
                    "continuum_arrival_claim_released_blocks": int(
                        state.get("arrival_claim_released_blocks", 0)
                    ),
                    "continuum_prior_kv_outcome": prior_outcome,
                    "continuum_prior_kv_evicted": (
                        int(state.get("turn_index", 0)) > 0
                        and prior_outcome != "reused"
                    ),
                    "continuum_continuation_was_pinned": prior is not None,
                    "continuum_prior_release": prior_release,
                    "continuum_prior_hard_released": prior_hard_released,
                    "continuum_hard_lease_id": (
                        hard_lease.lease_id if hard_lease is not None else None
                    ),
                    "continuum_hard_scientific_status": (
                        self.get_continuum_hard_scientific_status()
                    ),
                    "continuum_hard_admission_snapshot": (
                        self._hard_admission_snapshot()
                    ),
                    "continuum_v6_snapshot": self._continuum_v6_snapshot(),
                    "continuum_retained_block_ms_snapshot": (
                        self._retained_block_ms_snapshot(now)
                    ),
                    "continuum_stats": dict(self.continuum_stats),
                }
            )
        except Exception as exc:
            if not hard_enabled:
                raise
            self._record_hard_policy_failure(
                request,
                stage="post_base_payload",
                error=exc,
            )
            payload = dict(result) if isinstance(result, dict) else {}
            payload.update(
                {
                    "continuum_adapter": "current_vllm_v1",
                    "continuum_scheduler_request_id": str(request.request_id),
                    "continuum_hard_lease_id": (
                        hard_lease.lease_id if hard_lease is not None else None
                    ),
                    "continuum_hard_payload_complete": False,
                    "continuum_kv_blocked_before_first_admission": bool(
                        state.get("kv_blocked_before_first_admission", False)
                    ),
                    "continuum_hard_scientific_status": (
                        self.get_continuum_hard_scientific_status()
                    ),
                }
            )
        if hard_enabled:
            request._continuum_hard_free_processed = True
            request._continuum_hard_free_result = dict(payload)
        return payload

    @staticmethod
    def _hard_lease_enabled(params: dict[str, Any]) -> bool:
        return params.get("continuum_hard_lease_enabled") is True

    @staticmethod
    def _hard_admission_enabled(params: dict[str, Any]) -> bool:
        return params.get("continuum_hard_admission_enabled") is True

    def _record_hard_policy_failure(
        self,
        request: Any,
        *,
        stage: str,
        error: Exception,
    ) -> ContinuumHardPolicyFailure:
        request_id = (
            request if isinstance(request, str) else getattr(request, "request_id", "")
        )
        failure = ContinuumHardPolicyFailure(
            request_id=str(request_id),
            stage=stage,
            error_type=type(error).__name__,
            error_message=str(error)[:512],
        )
        self.continuum_stats["hard_policy_failures"] += 1
        if self._continuum_hard_first_failure is None:
            self._continuum_hard_first_failure = failure
        return failure

    def get_continuum_hard_scientific_status(self) -> dict[str, Any]:
        """Return the sticky validity state used by experiment gates."""

        failure = self._continuum_hard_first_failure
        return {
            "valid": failure is None,
            "policy_failure_count": int(self.continuum_stats["hard_policy_failures"]),
            "first_failure": (
                None
                if failure is None
                else {
                    "request_id": failure.request_id,
                    "stage": failure.stage,
                    "error_type": failure.error_type,
                    "error_message": failure.error_message,
                }
            ),
        }

    def _hard_admission_snapshot(self) -> dict[str, Any]:
        """Return cumulative live-admission evidence without draining it."""

        keys = (
            "hard_admission_probes",
            "hard_admission_observations",
            "hard_admission_prediction_mismatches",
            "hard_admission_flips",
            "hard_admission_actual_kv_blocked",
            "hard_admission_flip_actual_kv_blocked",
            "hard_admission_marginal_reclaimable_blocks",
            "hard_admission_candidate_overlap_blocks",
            "hard_admission_effective_capacity_gain_blocks",
            "hard_admission_action_events",
            "hard_admission_action_leases",
            "hard_admission_action_reclaimed_blocks",
            "hard_admission_progress_fallback_events",
            "hard_admission_ranked_fallback_events",
            "hard_admission_ranked_fallback_leases",
            "hard_admission_ranked_fallback_reclaimed_blocks",
            "hard_admission_ranked_fallback_evaluations",
            "hard_admission_ranked_fallback_overshoot_blocks",
            "hard_admission_adaptive_headroom_events",
            "hard_admission_adaptive_headroom_extra_leases",
            "hard_admission_adaptive_headroom_extra_blocks",
            "hard_admission_criticality_blind_actions",
            "hard_admission_criticality_blind_victim_contrasts",
            "hard_admission_criticality_blind_no_contrasts",
            "hard_admission_criticality_blind_matched_candidates",
            "hard_admission_flip_admitted_after_revocation",
            "hard_admission_subset_counterfactuals",
            "hard_admission_probe_duration_ns",
            "hard_admission_episodes",
            "hard_arrival_event_on_time",
            "hard_arrival_event_latched",
            "hard_arrival_event_late",
            "hard_logical_late_releases",
            "hard_continuation_pending_updates",
            "hard_continuation_critical_pending_updates",
            "hard_continuation_pending_late_updates",
            "hard_continuation_terminal_updates",
            "hard_continuation_state_missing",
        )
        return {
            "counters": {key: int(self.continuum_stats[key]) for key in keys},
            "last_flip": (
                None
                if self._continuum_hard_last_admission_flip is None
                else dict(self._continuum_hard_last_admission_flip)
            ),
        }

    def _continuum_v6_snapshot(self) -> dict[str, int]:
        keys = (
            "continuum_v6_requests",
            "continuum_v6_priority_arrivals",
            "continuum_v6_preempted_priority_events",
            "continuum_v6_pressure_checks",
            "continuum_v6_pressure_events",
            "continuum_v6_pressure_victims",
            "continuum_v6_pressure_released_protections",
            "continuum_v6_pressure_capacity_blocks",
            "continuum_v6_pressure_unresolved_events",
            "continuum_v6_pressure_actions_dropped",
            "continuum_v6_pressure_actions_drained",
        )
        snapshot = {key: int(self.continuum_stats[key]) for key in keys}
        snapshot.update(
            {
                "continuum_v6_pressure_actions_buffered": len(
                    self._continuum_v6_pressure_actions
                ),
                "continuum_v6_pressure_action_limit": (
                    self._continuum_v6_pressure_action_limit
                ),
            }
        )
        return snapshot

    def _record_continuum_v6_pressure_action(
        self,
        action: ContinuumV6PressureAction,
    ) -> None:
        if (
            len(self._continuum_v6_pressure_actions)
            >= self._continuum_v6_pressure_action_limit
        ):
            self.continuum_stats["continuum_v6_pressure_actions_dropped"] += 1
        self._continuum_v6_pressure_actions.append(action)

    def take_continuum_v6_pressure_actions(
        self,
    ) -> tuple[ContinuumV6PressureAction, ...]:
        """Drain bounded v6 pressure actions in release order."""

        actions = tuple(self._continuum_v6_pressure_actions)
        self._continuum_v6_pressure_actions.clear()
        self.continuum_stats["continuum_v6_pressure_actions_drained"] += len(actions)
        return actions

    @staticmethod
    def _hard_lease_event_payload(event: HardKVLeaseEvent) -> dict[str, Any]:
        payload = asdict(event)
        payload["content_handles"] = [handle.hex() for handle in event.content_handles]
        return payload

    def get_kv_cache_snapshot(self) -> dict[str, Any]:
        """Return occupancy plus drains of bounded Continuum evidence."""

        snapshot = super().get_kv_cache_snapshot()
        batch = self.take_continuum_hard_lease_event_batch()
        observations = self.take_continuum_hard_admission_observations()
        pressure_actions = self.take_continuum_v6_pressure_actions()
        snapshot.update(
            {
                "continuum_hard_lease_events": [
                    self._hard_lease_event_payload(event) for event in batch.events
                ],
                "continuum_hard_lease_groups": [
                    {
                        "lease_id": lease_id,
                        "event_ids": [event.event_id for event in events],
                    }
                    for lease_id, events in batch.lease_groups
                ],
                "continuum_hard_admission_observations": [
                    asdict(observation) for observation in observations
                ],
                "continuum_v6_pressure_actions": [
                    asdict(action) for action in pressure_actions
                ],
                "continuum_hard_admission_snapshot": (self._hard_admission_snapshot()),
                "continuum_hard_retention_snapshot": (self._hard_retention_snapshot()),
                "continuum_hard_scientific_status": (
                    self.get_continuum_hard_scientific_status()
                ),
                "continuum_v6_snapshot": self._continuum_v6_snapshot(),
            }
        )
        return snapshot

    def _rollback_new_hard_lease(
        self,
        lease: HardKVLease,
        retention_key: tuple[str, str, str, int] | None,
        *,
        reason: str,
    ) -> None:
        self._continuum_hard_recovery_lease_ids.add(lease.lease_id)
        try:
            release = self.kv_cache_manager.block_pool.release_hard_kv_lease(
                lease.lease_id,
                reason=reason,
                now=time.monotonic(),
            )
        except Exception as exc:
            self._record_hard_policy_failure(
                lease.owner_request_id,
                stage="source_retention_rollback",
                error=exc,
            )
            return
        terminal_ids = {
            *release.released_lease_ids,
            *release.already_terminal_lease_ids,
            *release.terminal_compacted_lease_ids,
        }
        if lease.lease_id in terminal_ids and retention_key is not None:
            self._continuum_hard_retention.pop(retention_key, None)
        if lease.lease_id in terminal_ids:
            self._continuum_hard_recovery_lease_ids.discard(lease.lease_id)

    @staticmethod
    def _hard_logical_block_ids(params: dict[str, Any]) -> tuple[int, ...]:
        block_ids = {
            int(block_id)
            for intent in params.get("kv_policy_intents") or ()
            if isinstance(intent, dict)
            and intent.get("action") == "keep_gpu_hard_leased"
            for block_id in intent.get("logical_block_ids") or ()
        }
        return tuple(sorted(block_ids))

    @staticmethod
    def _required_hard_text(params: dict[str, Any], key: str) -> str:
        value = params.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"hard lease metadata requires {key}")
        return value

    def _hard_retention_key(
        self,
        params: dict[str, Any],
        *,
        expected_child_turn: int,
    ) -> tuple[str, str, str, int]:
        program_id = self._required_hard_text(params, "continuum_program_id")
        workflow_id = self._required_hard_text(params, "continuum_workflow_id")
        if workflow_id != program_id:
            raise ValueError("hard lease workflow_id must equal program_id")
        run_id = self._required_hard_text(params, "offload_run_id")
        phase = self._required_hard_text(params, "offload_phase")
        if expected_child_turn < 0:
            raise ValueError("hard lease expected child turn must be non-negative")
        return run_id, phase, workflow_id, expected_child_turn

    def _validate_hard_request_configuration(
        self,
        request: Any,
        params: dict[str, Any],
    ) -> None:
        self._validate_hard_admission_configuration(request, params)
        turn_index = params.get("continuum_turn_index")
        if (
            isinstance(turn_index, bool)
            or not isinstance(turn_index, int)
            or turn_index < 0
        ):
            raise ValueError("hard lease turn index must be a non-negative integer")
        ttl_ms = params.get("continuum_ttl_ms")
        if (
            isinstance(ttl_ms, bool)
            or not isinstance(ttl_ms, (int, float))
            or not math.isfinite(float(ttl_ms))
            or float(ttl_ms) <= 0
        ):
            raise ValueError("hard lease TTL must be finite and positive")
        logical_ttl_ms = params.get("continuum_hard_lease_logical_ttl_ms")
        if (
            isinstance(logical_ttl_ms, bool)
            or not isinstance(logical_ttl_ms, (int, float))
            or not math.isfinite(float(logical_ttl_ms))
            or float(logical_ttl_ms) <= 0.0
            or float(logical_ttl_ms) > float(ttl_ms)
        ):
            raise ValueError(
                "hard lease logical TTL must be positive and no larger than "
                "the physical TTL"
            )
        event_time_enabled = bool(
            params.get("continuum_hard_lease_event_time_enabled", False)
        )
        initial_state = params.get(
            "continuum_hard_lease_initial_continuation_state",
            "unresolved",
        )
        if initial_state not in {"unresolved", "critical_pending"}:
            raise ValueError("hard lease has invalid initial continuation state")
        initial_latched = params.get(
            "continuum_hard_lease_initial_continuation_latched",
            False,
        )
        if not isinstance(initial_latched, bool):
            raise ValueError("hard lease has invalid initial continuation latch")
        if initial_latched and (
            initial_state != "critical_pending" or not event_time_enabled
        ):
            raise ValueError(
                "hard lease initial continuation latch requires "
                "critical_pending event-time mode"
            )
        _validate_hard_lease_dependency_wait(
            params.get("continuum_hard_lease_dependency_wait_class"),
            params.get("continuum_hard_lease_dependency_wait_deadline_mono"),
        )
        if event_time_enabled and turn_index > 0:
            client_submit_mono = params.get("continuum_client_submit_mono")
            if (
                isinstance(client_submit_mono, bool)
                or not isinstance(client_submit_mono, (int, float))
                or not math.isfinite(float(client_submit_mono))
            ):
                raise ValueError(
                    "event-time continuation requires a finite client submit time"
                )
        self._hard_retention_key(
            params,
            expected_child_turn=turn_index + 1,
        )
        if not bool(
            params.get("continuum_last_turn", False)
        ) and not self._hard_logical_block_ids(params):
            raise ValueError("hard lease non-final turn requires selected blocks")

    def _validate_hard_admission_configuration(
        self,
        request: Any,
        params: dict[str, Any],
    ) -> None:
        if params.get("continuum_hard_lease_scope") != (
            "unitary_full_attention_decoder_v1"
        ):
            raise RuntimeError("unsupported Continuum hard admission scope")
        self._validate_hard_lease_scope(request)
        policy = params.get("continuum_hard_admission_policy")
        if policy not in (
            "observe_only",
            "observe_selective_v1",
            "revoke_all_on_flip_v1",
            "selective_episode_v1",
            "selective_episode_v2",
            "selective_episode_v3",
            "selective_episode_v4",
            "selective_episode_v5",
            "selective_episode_v5_adaptive_headroom",
            CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
            CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
            CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
        ):
            raise ValueError("unsupported hard admission policy")
        episode_attempts = params.get("continuum_hard_admission_episode_min_attempts")
        if (
            isinstance(episode_attempts, bool)
            or not isinstance(episode_attempts, int)
            or episode_attempts <= 0
        ):
            raise ValueError("hard admission episode attempts must be positive")
        episode_blocked_ms = params.get(
            "continuum_hard_admission_episode_min_blocked_ms"
        )
        if (
            isinstance(episode_blocked_ms, bool)
            or not isinstance(episode_blocked_ms, (int, float))
            or not math.isfinite(float(episode_blocked_ms))
            or float(episode_blocked_ms) < 0.0
        ):
            raise ValueError("hard admission episode blocked time must be non-negative")
        subset_limit = params.get("continuum_hard_admission_subset_limit")
        if (
            isinstance(subset_limit, bool)
            or not isinstance(subset_limit, int)
            or not 1 <= subset_limit <= 8
        ):
            raise ValueError("hard admission subset limit must be in [1, 8]")
        overlimit_policy = params.get(
            "continuum_hard_admission_overlimit_policy",
            HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
        )
        if overlimit_policy not in _HARD_ADMISSION_OVERLIMIT_POLICIES:
            raise ValueError("unsupported hard admission over-limit policy")
        if (
            overlimit_policy == HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
            and policy != "selective_episode_v5_adaptive_headroom"
        ):
            raise ValueError(
                "v5 ranked over-limit fallback requires the adaptive v5 policy"
            )
        max_extra_leases = params.get(
            "continuum_hard_admission_adaptive_headroom_max_extra_leases"
        )
        if (
            isinstance(max_extra_leases, bool)
            or not isinstance(max_extra_leases, int)
            or not 0 <= max_extra_leases <= subset_limit
        ):
            raise ValueError(
                "adaptive headroom extra lease limit must be in [0, subset limit]"
            )
        max_extra_blocks = params.get(
            "continuum_hard_admission_adaptive_headroom_max_extra_blocks"
        )
        if (
            isinstance(max_extra_blocks, bool)
            or not isinstance(max_extra_blocks, int)
            or max_extra_blocks < 0
        ):
            raise ValueError("adaptive headroom extra block limit must be non-negative")
        off_critical_non_confirmed_only = params.get(
            "continuum_hard_admission_adaptive_headroom_"
            "off_critical_non_confirmed_only",
            False,
        )
        if not isinstance(off_critical_non_confirmed_only, bool):
            raise ValueError("adaptive headroom extra eligibility flag must be boolean")
        self._required_hard_text(params, "offload_run_id")
        self._required_hard_text(params, "offload_phase")
        self._required_hard_text(params, "offload_trace_id")
        self._required_hard_text(params, "offload_trace_file")

    def _hard_prior_for_arrival(
        self,
        params: dict[str, Any],
    ) -> tuple[tuple[str, str, str, int] | None, dict[str, Any] | None]:
        child_turn = int(params.get("continuum_turn_index", 0))
        if child_turn <= 0:
            return None, None
        key = self._hard_retention_key(
            params,
            expected_child_turn=child_turn,
        )
        prior = self._continuum_hard_retention.get(key)
        if prior is None:
            return key, None
        expected = {
            "run_id": key[0],
            "phase": key[1],
            "workflow_id": key[2],
            "program_id": str(params["continuum_program_id"]),
            "expected_child_turn_index": child_turn,
            "source_turn_index": child_turn - 1,
        }
        mismatched = [
            name for name, value in expected.items() if prior.get(name) != value
        ]
        source_request_id = prior.get("source_request_id")
        lease_id = prior.get("lease_id")
        lineage_errors = mismatched or ["source_request_id"]
        if (
            mismatched
            or not isinstance(source_request_id, str)
            or not source_request_id
        ):
            raise RuntimeError(f"hard lease prior lineage mismatch: {lineage_errors}")
        if not isinstance(lease_id, str) or not lease_id:
            raise RuntimeError("hard lease prior has no exact lease handle")
        active_ids = {
            lease.lease_id
            for lease in self.kv_cache_manager.block_pool.get_hard_kv_leases()
        }
        if lease_id not in active_ids:
            self._continuum_hard_retention.pop(key)
            self.continuum_stats["hard_stale_retention_prunes"] += 1
            return key, None
        return key, prior

    def update_continuation_lease_state(
        self,
        run_id: str,
        phase: str,
        workflow_id: str,
        expected_child_turn_index: int,
        state: str,
        event_mono: float,
        critical_path_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Apply an orchestrator-known branch decision to one retained lease."""

        if not isinstance(run_id, str) or not run_id:
            raise ValueError("continuation state requires a non-empty run_id")
        if not isinstance(phase, str) or not phase:
            raise ValueError("continuation state requires a non-empty phase")
        if not isinstance(workflow_id, str) or not workflow_id:
            raise ValueError("continuation state requires a non-empty workflow_id")
        if (
            isinstance(expected_child_turn_index, bool)
            or not isinstance(expected_child_turn_index, int)
            or expected_child_turn_index <= 0
        ):
            raise ValueError("expected child turn must be a positive integer")
        if state not in (
            "critical_pending",
            "confirmed_pending",
            "terminal_confirmed",
        ):
            raise ValueError("unsupported continuation lease state")
        if (
            isinstance(event_mono, bool)
            or not isinstance(event_mono, (int, float))
            or not math.isfinite(float(event_mono))
        ):
            raise ValueError("continuation state event time must be finite")
        if (
            isinstance(critical_path_weight, bool)
            or not isinstance(critical_path_weight, (int, float))
            or not math.isfinite(float(critical_path_weight))
            or float(critical_path_weight) < 0.0
        ):
            raise ValueError(
                "continuation critical-path weight must be finite and non-negative"
            )

        now = time.monotonic()
        if float(event_mono) > now:
            raise ValueError("continuation state event time exceeds scheduler time")
        self._expire_continuum_hard_leases(now)
        key = (
            run_id,
            phase,
            workflow_id,
            expected_child_turn_index,
        )
        retention = self._continuum_hard_retention.get(key)
        if retention is None:
            self.continuum_stats["hard_continuation_state_missing"] += 1
            return {
                "status": "missing",
                "state": state,
                "retention_key": key,
            }
        lease_id = retention.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            raise RuntimeError("continuation retention has no exact lease handle")
        if float(event_mono) < float(retention["start_mono"]):
            raise ValueError("continuation state predates lease acquisition")

        if state == "terminal_confirmed":
            release = self._release_continuum_hard_leases(
                (lease_id,),
                reason="continuation_terminal_confirmed",
                now=now,
            )
            if release is None or release.released_lease_ids != (lease_id,):
                raise RuntimeError("terminal update did not release its exact lease")
            self.continuum_stats["hard_continuation_terminal_updates"] += 1
            return {
                "status": "released",
                "state": state,
                "lease_id": lease_id,
                "marginal_reclaimable_blocks": (release.marginal_reclaimable_blocks),
            }

        previous_state = str(retention.get("continuation_state", "unresolved"))
        allowed_previous_states = {
            "critical_pending": {
                "unresolved",
                "critical_pending",
                "critical_pending_late",
            },
            "confirmed_pending": {
                "unresolved",
                "critical_pending",
                "critical_pending_late",
                "confirmed_pending",
                "confirmed_pending_late",
            },
        }
        if previous_state not in allowed_previous_states[state]:
            raise ValueError(
                f"invalid continuation state transition: {previous_state} -> {state}"
            )

        logical_deadline = float(retention["original_logical_deadline_mono"])
        wait_class = retention.get("dependency_wait_class")
        dependency_deadline = retention.get("dependency_wait_deadline_mono")
        renewal_target_deadline = retention.get(
            "effective_dependency_wait_deadline_mono"
        )
        if wait_class is not None and renewal_target_deadline is None:
            renewal_target_deadline = min(
                logical_deadline,
                (
                    float(event_mono) + float(retention["arrival_max_ms"]) / 1000.0
                    if wait_class == "immediate_child_pending"
                    else float(dependency_deadline)
                ),
            )
            retention["effective_dependency_wait_deadline_mono"] = (
                renewal_target_deadline
            )
        deadline_eligible = float(event_mono) < logical_deadline
        latch_eligible = bool(retention.get("continuation_eligibility_latched", False))
        dependency_eligible = (
            float(event_mono) < renewal_target_deadline
            if renewal_target_deadline is not None
            else True
        )
        eligible = (
            dependency_eligible
            if renewal_target_deadline is not None
            else deadline_eligible or latch_eligible
        )
        if not eligible:
            retention["continuation_state"] = f"{state}_late"
            retention["continuation_event_mono"] = float(event_mono)
            release = self._release_continuum_hard_leases(
                (lease_id,),
                reason=(
                    "continuation_state_dependency_deadline_missed"
                    if renewal_target_deadline is not None
                    else "continuation_state_logical_deadline_missed"
                ),
                now=now,
            )
            if release is None or release.released_lease_ids != (lease_id,):
                raise RuntimeError("late continuation state did not release its lease")
            self.continuum_stats["hard_continuation_pending_late_updates"] += 1
            return {
                "status": "late",
                "state": f"{state}_late",
                "lease_id": lease_id,
                "eligible": False,
                "eligibility_source": "none",
                "late_reason": (
                    "event_at_or_after_renewal_target"
                    if renewal_target_deadline is not None
                    else "event_at_or_after_logical_deadline"
                ),
                "event_mono": float(event_mono),
                "logical_deadline_mono": logical_deadline,
                "dependency_wait_class": wait_class,
                "dependency_wait_deadline_mono": dependency_deadline,
                "renewal_target_deadline_mono": renewal_target_deadline,
                "deadline_boundary": "event_mono < renewal_target_deadline_mono",
                "physical_deadline_mono": float(retention["deadline_mono"]),
                "released_marginal_reclaimable_blocks": (
                    release.marginal_reclaimable_blocks
                ),
            }
        retention["continuation_state"] = state
        retention["continuation_event_mono"] = float(event_mono)
        retention["critical_path_weight"] = max(
            float(retention.get("critical_path_weight", 0.0)),
            float(critical_path_weight),
        )
        if eligible:
            if deadline_eligible:
                retention["continuation_eligibility_latched"] = True
                retention["continuation_eligibility_event_mono"] = float(event_mono)
                retention["continuation_eligibility_state"] = state
            owner_request_id = str(retention["source_request_id"])
            owner_leases = self.kv_cache_manager.block_pool.get_hard_kv_leases(
                owner_request_id
            )
            if tuple(lease.lease_id for lease in owner_leases) != (lease_id,):
                raise RuntimeError(
                    "pending renewal does not resolve to one exact lease"
                )
            if (
                renewal_target_deadline is not None
                and now >= renewal_target_deadline
                and owner_leases[0].renewed_at is None
            ):
                retention["continuation_state"] = f"{state}_late"
                release = self._release_continuum_hard_leases(
                    (lease_id,),
                    reason="continuation_state_renewal_deadline_elapsed",
                    now=now,
                )
                if release is None or release.released_lease_ids != (lease_id,):
                    raise RuntimeError(
                        "elapsed continuation renewal did not release its lease"
                    )
                self.continuum_stats["hard_continuation_pending_late_updates"] += 1
                return {
                    "status": "late",
                    "state": f"{state}_late",
                    "lease_id": lease_id,
                    "eligible": False,
                    "eligibility_source": "none",
                    "late_reason": "scheduler_at_or_after_renewal_target",
                    "event_mono": float(event_mono),
                    "logical_deadline_mono": logical_deadline,
                    "dependency_wait_class": wait_class,
                    "dependency_wait_deadline_mono": dependency_deadline,
                    "renewal_target_deadline_mono": renewal_target_deadline,
                    "deadline_boundary": (
                        "scheduler_now < renewal_target_deadline_mono"
                    ),
                    "physical_deadline_mono": float(retention["deadline_mono"]),
                    "released_marginal_reclaimable_blocks": (
                        release.marginal_reclaimable_blocks
                    ),
                }
            if owner_leases[0].renewed_at is None:
                renewal_hold_ms = float(retention["arrival_max_ms"])
                if renewal_target_deadline is not None:
                    renewal_hold_ms = (renewal_target_deadline - now) * 1000.0
                renewed = (
                    self.kv_cache_manager.block_pool.renew_hard_kv_leases_for_owner(
                        owner_request_id,
                        max_hold_ms=renewal_hold_ms,
                        now=now,
                        reason="continuation_pending_confirmed",
                    )
                )
                if tuple(lease.lease_id for lease in renewed) != (lease_id,):
                    raise RuntimeError("pending renewal returned an unexpected lease")
                retention["deadline_mono"] = renewed[0].deadline
                retention["physical_deadline_mono"] = renewed[0].deadline
                retention["renewed_at"] = renewed[0].renewed_at
                self.continuum_stats["hard_renewed_leases"] += 1
            counter = (
                "hard_continuation_critical_pending_updates"
                if state == "critical_pending"
                else "hard_continuation_pending_updates"
            )
            self.continuum_stats[counter] += 1
        return {
            "status": "updated" if eligible else "late",
            "state": retention["continuation_state"],
            "lease_id": lease_id,
            "eligible": eligible,
            "eligibility_source": (
                "logical_deadline" if deadline_eligible else "continuation_state_latch"
            ),
            "event_mono": float(event_mono),
            "logical_deadline_mono": logical_deadline,
            "dependency_wait_class": wait_class,
            "dependency_wait_deadline_mono": dependency_deadline,
            "renewal_target_deadline_mono": renewal_target_deadline,
            "deadline_boundary": (
                "event_mono < renewal_target_deadline_mono"
                if renewal_target_deadline is not None
                else "event_mono < original_logical_deadline_mono or latched"
            ),
            "physical_deadline_mono": float(retention["deadline_mono"]),
        }

    @staticmethod
    def _hard_arrival_event_status(
        prior: dict[str, Any],
        params: dict[str, Any],
        *,
        scheduler_arrival_mono: float,
    ) -> dict[str, Any]:
        """Classify continuation eligibility on the client submit timeline."""

        enabled = bool(prior.get("event_time_enabled", False))
        if enabled != bool(
            params.get("continuum_hard_lease_event_time_enabled", False)
        ):
            raise RuntimeError("hard lease event-time mode changed across an edge")
        logical_deadline = float(prior["logical_deadline_mono"])
        if not enabled:
            return {
                "mode": "scheduler_arrival_legacy",
                "event_mono": scheduler_arrival_mono,
                "logical_deadline_mono": logical_deadline,
                "eligible": scheduler_arrival_mono < float(prior["deadline_mono"]),
                "logical_lateness_ms": (scheduler_arrival_mono - logical_deadline)
                * 1000.0,
            }
        event_mono = float(params["continuum_client_submit_mono"])
        if event_mono > scheduler_arrival_mono:
            raise ValueError("client submit time exceeds scheduler arrival time")
        if event_mono < float(prior["start_mono"]):
            raise ValueError("client submit time precedes source lease acquisition")
        deadline_eligible = event_mono < logical_deadline
        continuation_state = str(prior.get("continuation_state", "unresolved"))
        latch_eligible = bool(
            prior.get("continuation_eligibility_latched", False)
        ) and continuation_state in {"critical_pending", "confirmed_pending"}
        if latch_eligible and event_mono < float(prior["continuation_event_mono"]):
            raise ValueError(
                "child submit time precedes "
                f"{continuation_state.removesuffix('_pending')} continuation state"
            )
        return {
            "mode": (
                "client_submit_event_time"
                if deadline_eligible
                else "continuation_state_latch"
                if latch_eligible
                else "client_submit_event_time"
            ),
            "event_mono": event_mono,
            "logical_deadline_mono": logical_deadline,
            "eligible": deadline_eligible or latch_eligible,
            "logical_lateness_ms": (event_mono - logical_deadline) * 1000.0,
        }

    def _renew_hard_prior(
        self,
        prior: dict[str, Any],
        *,
        params: dict[str, Any],
        now: float,
    ) -> HardKVLease:
        lease_id = str(prior["lease_id"])
        owner_request_id = str(prior["source_request_id"])
        owner_leases = self.kv_cache_manager.block_pool.get_hard_kv_leases(
            owner_request_id
        )
        if tuple(lease.lease_id for lease in owner_leases) != (lease_id,):
            raise RuntimeError(
                "hard lease arrival renewal does not resolve to one exact handle"
            )
        if owner_leases[0].renewed_at is not None:
            prior["deadline_mono"] = owner_leases[0].deadline
            prior["physical_deadline_mono"] = owner_leases[0].deadline
            prior["renewed_at"] = owner_leases[0].renewed_at
            return owner_leases[0]
        renewed = self.kv_cache_manager.block_pool.renew_hard_kv_leases_for_owner(
            owner_request_id,
            max_hold_ms=float(
                params.get("continuum_hard_lease_arrival_max_ms", 1000.0)
            ),
            now=now,
            reason="continuation_arrived",
        )
        if tuple(lease.lease_id for lease in renewed) != (lease_id,):
            raise RuntimeError(
                "hard lease arrival renewal returned an unexpected handle"
            )
        prior["deadline_mono"] = renewed[0].deadline
        prior["physical_deadline_mono"] = renewed[0].deadline
        prior["renewed_at"] = renewed[0].renewed_at
        self.continuum_stats["hard_renewed_leases"] += 1
        return renewed[0]

    def _release_hard_prior(
        self,
        state: dict[str, Any],
        *,
        reason: str,
        now: float,
    ) -> bool:
        lease_id = state.get("hard_prior_lease_id")
        if state.get("hard_prior_released") or not isinstance(lease_id, str):
            return False
        release = self.kv_cache_manager.block_pool.release_hard_kv_lease(
            lease_id,
            reason=reason,
            now=now,
        )
        terminal_ids = {
            *release.released_lease_ids,
            *release.already_terminal_lease_ids,
            *release.terminal_compacted_lease_ids,
        }
        if lease_id not in terminal_ids:
            raise RuntimeError("hard lease release returned no terminal disposition")
        prior = state.get("prior_retention")
        if isinstance(prior, dict):
            self._account_retention_record(prior, now=now)
        state["hard_prior_lease_id"] = None
        state["hard_prior_released"] = True
        return release.released_lease_ids == (lease_id,)

    def _expire_continuum_hard_leases(self, now: float) -> None:
        release = self.kv_cache_manager.block_pool.expire_hard_kv_leases(now)
        if release is not None:
            self.continuum_stats["hard_expired_leases"] += len(
                release.released_lease_ids
            )
        active_ids = {
            lease.lease_id
            for lease in self.kv_cache_manager.block_pool.get_hard_kv_leases()
        }
        self._continuum_hard_recovery_lease_ids.intersection_update(active_ids)
        stale_keys = [
            key
            for key, retention in self._continuum_hard_retention.items()
            if retention.get("lease_id") not in active_ids
        ]
        for key in stale_keys:
            retention = self._continuum_hard_retention.pop(key)
            self._account_retention_record(retention, now=now)
        self.continuum_stats["hard_stale_retention_prunes"] += len(stale_keys)
        for state in self._continuum_request_state.values():
            lease_id = state.get("hard_prior_lease_id")
            if isinstance(lease_id, str) and lease_id not in active_ids:
                state["hard_prior_lease_id"] = None
                state["hard_prior_released"] = True

    def _preflight_hard_retention_insert(
        self,
        key: tuple[str, str, str, int],
    ) -> None:
        if key in self._continuum_hard_retention:
            raise RuntimeError(f"hard lease retention key already exists: {key}")
        if (
            len(self._continuum_hard_retention)
            + len(self._continuum_hard_recovery_lease_ids)
            >= self._continuum_hard_retention_limit
        ):
            raise RuntimeError("Continuum hard retention map limit reached")

    def _hard_completion_is_eligible(
        self,
        request: Any,
        params: dict[str, Any],
    ) -> bool:
        successful = {
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        }
        return (
            request.status in successful
            and not bool(params.get("continuum_last_turn", False))
            and float(params.get("continuum_ttl_ms", 0.0)) > 0
            and bool(self._hard_logical_block_ids(params))
        )

    def _validate_hard_lease_scope(self, request: Any) -> None:
        if (
            getattr(self, "connector", None) is not None
            or getattr(self, "ec_connector", None) is not None
        ):
            raise RuntimeError("P0b-1 hard lease scope excludes connectors")
        if getattr(request, "stream_prefill", False):
            raise RuntimeError("P0b-1 hard lease scope excludes stream-prefill")
        if getattr(request, "resumable", False):
            raise RuntimeError("P0b-1 hard lease scope excludes resumable requests")
        has_encoder_inputs = getattr(request, "has_encoder_inputs", None)
        if callable(has_encoder_inputs) and has_encoder_inputs():
            raise RuntimeError("P0b-1 hard lease scope excludes encoder inputs")
        coordinator = self.kv_cache_manager.coordinator
        if not isinstance(coordinator, UnitaryKVCacheCoordinator):
            raise RuntimeError("P0b-1 hard lease requires a unitary KV coordinator")
        if type(coordinator.kv_cache_spec) is not FullAttentionSpec:
            raise RuntimeError("P0b-1 hard lease requires native FullAttentionSpec")

    def _acquire_hard_lease(
        self,
        request: Any,
        *,
        params: dict[str, Any],
        now: float,
    ) -> HardKVLease:
        self._validate_hard_request_configuration(request, params)
        grouped_blocks = tuple(
            list(group)
            for group in self.kv_cache_manager.coordinator.get_blocks(
                request.request_id
            )
        )
        if len(grouped_blocks) != 1:
            raise RuntimeError("P0b-1 hard lease requires one KV block group")
        logical_ids = self._hard_logical_block_ids(params)
        if any(
            block_id < 0 or block_id >= len(grouped_blocks[0])
            for block_id in logical_ids
        ):
            raise RuntimeError(
                "hard lease intent references an unavailable logical block"
            )
        selected = [grouped_blocks[0][block_id] for block_id in logical_ids]
        pool = self.kv_cache_manager.block_pool
        selected_generations = {
            (block.block_id, pool.allocation_generations[block.block_id])
            for block in selected
        }
        soft_overlap = [
            protection
            for protection in pool._ttl_protections.values()
            if (protection.physical_slot, protection.allocation_generation)
            in selected_generations
        ]
        if soft_overlap:
            raise RuntimeError("hard lease selected a soft-TTL-protected generation")
        self.kv_cache_manager.block_pool.sync_request_bindings(
            request,
            grouped_blocks,
            reason="continuum_hard_acquire",
        )
        workflow_id = self._required_hard_text(params, "continuum_workflow_id")
        source_turn = int(params["continuum_turn_index"])
        run_id = self._required_hard_text(params, "offload_run_id")
        phase = self._required_hard_text(params, "offload_phase")
        operation_id = (
            f"hard-acquire:{run_id}:{phase}:{workflow_id}:"
            f"turn:{source_turn}:request:{request.request_id}"
        )
        lineage = HardKVLeaseLineage(
            workflow_id=workflow_id,
            source_turn_index=source_turn,
            expected_child_turn_index=source_turn + 1,
            run_id=run_id,
            phase=phase,
            trace_id=self._required_hard_text(params, "offload_trace_id"),
            trace_file=self._required_hard_text(params, "offload_trace_file"),
            operation_id=operation_id,
            parent_event_id=None,
        )
        lease = self.kv_cache_manager.block_pool.acquire_hard_kv_lease(
            str(request.request_id),
            selected,
            max_hold_ms=float(params["continuum_ttl_ms"]),
            now=now,
            reason="source_completed",
            lineage=lineage,
        )
        return lease

    def _hard_retention_record(
        self,
        request: Any,
        *,
        params: dict[str, Any],
        lease: HardKVLease,
    ) -> dict[str, Any]:
        source_turn = int(params["continuum_turn_index"])
        workflow_id = self._required_hard_text(params, "continuum_workflow_id")
        logical_ttl_ms = float(params["continuum_hard_lease_logical_ttl_ms"])
        initial_state = str(
            params.get(
                "continuum_hard_lease_initial_continuation_state",
                "unresolved",
            )
        )
        initial_latched = bool(
            params.get(
                "continuum_hard_lease_initial_continuation_latched",
                False,
            )
        )
        dependency_wait_class, dependency_wait_deadline_mono = (
            _validate_hard_lease_dependency_wait(
                params.get("continuum_hard_lease_dependency_wait_class"),
                params.get("continuum_hard_lease_dependency_wait_deadline_mono"),
            )
        )
        original_logical_deadline_mono = lease.acquired_at + logical_ttl_ms / 1000.0
        return {
            "kind": "hard",
            "lease_id": lease.lease_id,
            "source_request_id": str(request.request_id),
            "owner_request_id": str(request.request_id),
            "program_id": str(params["continuum_program_id"]),
            "workflow_id": workflow_id,
            "run_id": self._required_hard_text(params, "offload_run_id"),
            "phase": self._required_hard_text(params, "offload_phase"),
            "source_turn_index": source_turn,
            "expected_child_turn_index": source_turn + 1,
            "turn_index": source_turn,
            "start_mono": lease.acquired_at,
            "deadline_mono": lease.deadline,
            "physical_deadline_mono": lease.deadline,
            "logical_deadline_mono": original_logical_deadline_mono,
            "original_logical_deadline_mono": original_logical_deadline_mono,
            "dependency_wait_class": dependency_wait_class,
            "dependency_wait_deadline_mono": dependency_wait_deadline_mono,
            "effective_dependency_wait_deadline_mono": None,
            "logical_ttl_ms": logical_ttl_ms,
            "physical_ttl_ms": float(params["continuum_ttl_ms"]),
            "arrival_max_ms": float(
                params.get("continuum_hard_lease_arrival_max_ms", 1000.0)
            ),
            "event_time_enabled": bool(
                params.get("continuum_hard_lease_event_time_enabled", False)
            ),
            "continuation_state": initial_state,
            "continuation_event_mono": (lease.acquired_at if initial_latched else None),
            "continuation_eligibility_latched": initial_latched,
            "continuation_eligibility_event_mono": (
                lease.acquired_at if initial_latched else None
            ),
            "continuation_eligibility_state": (
                initial_state if initial_latched else None
            ),
            "critical_path_weight": float(
                params.get("continuum_hard_lease_critical_path_weight", 0.0)
            ),
            "ttl_decision": dict(params.get("continuum_ttl_decision") or {}),
            "block_count": len(lease.blocks),
            "retained_tokens": len(lease.blocks) * self.block_size,
        }

    def _hard_retention_snapshot(self) -> dict[str, Any]:
        pool = self.kv_cache_manager.block_pool
        return {
            "active_retention_pointers": len(self._continuum_hard_retention),
            "active_recovery_pointers": len(self._continuum_hard_recovery_lease_ids),
            "active_leases": len(pool.get_hard_kv_leases()),
            "terminal_event_reservations": (
                pool._hard_kv_lease_terminal_event_reservations
            ),
            "retained_events": len(pool._hard_kv_lease_events),
            "active_soft_protections": len(pool._ttl_protections),
            "active_retention_records": [
                {
                    "lease_id": record["lease_id"],
                    "source_request_id": record["source_request_id"],
                    "program_id": record["program_id"],
                    "workflow_id": record["workflow_id"],
                    "run_id": record["run_id"],
                    "phase": record["phase"],
                    "source_turn_index": record["source_turn_index"],
                    "expected_child_turn_index": record["expected_child_turn_index"],
                    "dependency_wait_class": record.get("dependency_wait_class"),
                    "original_logical_deadline_mono": record[
                        "original_logical_deadline_mono"
                    ],
                    "dependency_wait_deadline_mono": record.get(
                        "dependency_wait_deadline_mono"
                    ),
                    "effective_dependency_wait_deadline_mono": record.get(
                        "effective_dependency_wait_deadline_mono"
                    ),
                    "physical_deadline_mono": record["physical_deadline_mono"],
                    "continuation_state": record["continuation_state"],
                    "block_count": record["block_count"],
                    "retained_tokens": record["retained_tokens"],
                }
                for _, record in sorted(self._continuum_hard_retention.items())
            ],
        }

    def take_continuum_hard_lease_event_batch(
        self,
    ) -> ContinuumHardLeaseEventBatch:
        """Drain once and retain canonical order plus exact lease groups."""

        events = self.kv_cache_manager.block_pool.take_hard_kv_lease_events()
        self.continuum_stats["hard_events_drained"] += len(events)
        grouped: dict[str, list[HardKVLeaseEvent]] = {}
        for event in events:
            grouped.setdefault(event.lease_id, []).append(event)
        return ContinuumHardLeaseEventBatch(
            events=events,
            lease_groups=tuple(
                (lease_id, tuple(group)) for lease_id, group in grouped.items()
            ),
        )

    def _hard_admission_episode_snapshot(
        self,
        request_id: str,
        *,
        decision_time: float,
    ) -> dict[str, Any]:
        state = self._continuum_hard_admission_episodes.get(request_id)
        if state is None:
            self._continuum_hard_admission_episode_sequence += 1
            state = {
                "episode_id": (
                    f"episode:{self._continuum_hard_admission_episode_sequence}:"
                    f"{request_id}"
                ),
                "start_time": decision_time,
                "attempts": 0,
            }
            self._continuum_hard_admission_episodes[request_id] = state
            self.continuum_stats["hard_admission_episodes"] += 1
        state["attempts"] = int(state["attempts"]) + 1
        return {
            "episode_id": str(state["episode_id"]),
            "start_time": float(state["start_time"]),
            "attempts": int(state["attempts"]),
            "blocked_ms": max(
                0.0,
                (decision_time - float(state["start_time"])) * 1000.0,
            ),
        }

    @staticmethod
    def _hard_admission_required_reclaim_blocks(
        counterfactual: HardKVAdmissionCounterfactual,
    ) -> int:
        deficits = [
            max(
                0,
                counterfactual.step_required_blocks_now
                - counterfactual.step_available_blocks_now,
            )
        ]
        if (
            counterfactual.full_gate_enabled
            and counterfactual.full_required_blocks_now is not None
            and counterfactual.full_available_blocks_now is not None
        ):
            deficits.append(
                max(
                    0,
                    counterfactual.full_required_blocks_now
                    - counterfactual.full_available_blocks_now,
                )
            )
        return max(deficits)

    def _hard_admission_loss_proxies(
        self,
        lease_ids: tuple[str, ...],
        *,
        decision_time: float,
    ) -> tuple[int, int, int, float, int, float | None, float | None]:
        arrived_ids = {
            str(state["hard_prior_lease_id"])
            for state in self._continuum_request_state.values()
            if isinstance(state.get("hard_prior_lease_id"), str)
        }
        retention_by_id = {
            str(retention["lease_id"]): retention
            for retention in self._continuum_hard_retention.values()
            if isinstance(retention.get("lease_id"), str)
        }
        for state in self._continuum_request_state.values():
            lease_id = state.get("hard_prior_lease_id")
            prior = state.get("prior_retention")
            if isinstance(lease_id, str) and isinstance(prior, dict):
                retention_by_id[lease_id] = prior
        active_by_id = {
            lease.lease_id: lease
            for lease in self.kv_cache_manager.block_pool.get_hard_kv_leases()
        }
        retained_tokens = 0
        logical_ttl_token_ms = 0.0
        remaining_horizon_token_ms = 0.0
        logical_ttl_known = True
        confirmed_pending_count = 0
        critical_pending_count = 0
        critical_path_weight = 0.0
        for lease_id in lease_ids:
            retention = retention_by_id.get(lease_id)
            if retention is not None:
                lease_retained_tokens = int(retention.get("retained_tokens", 0))
                raw_logical_ttl_ms = retention.get("logical_ttl_ms")
                valid_logical_ttl = (
                    isinstance(raw_logical_ttl_ms, (int, float))
                    and not isinstance(raw_logical_ttl_ms, bool)
                    and math.isfinite(float(raw_logical_ttl_ms))
                    and float(raw_logical_ttl_ms) > 0.0
                )
                logical_ttl_ms = float(raw_logical_ttl_ms) if valid_logical_ttl else 0.0
                logical_ttl_known = logical_ttl_known and valid_logical_ttl
                raw_logical_deadline = retention.get("logical_deadline_mono")
                valid_logical_deadline = (
                    isinstance(raw_logical_deadline, (int, float))
                    and not isinstance(raw_logical_deadline, bool)
                    and math.isfinite(float(raw_logical_deadline))
                )
                remaining_horizon_ms = (
                    max(
                        0.0,
                        (float(raw_logical_deadline) - decision_time) * 1000.0,
                    )
                    if valid_logical_deadline
                    else 0.0
                )
                logical_ttl_known = logical_ttl_known and valid_logical_deadline
                if retention.get("continuation_state") == "confirmed_pending":
                    confirmed_pending_count += 1
                if retention.get("continuation_state") == "critical_pending":
                    critical_pending_count += 1
                raw_critical_path_weight = retention.get(
                    "critical_path_weight",
                    0.0,
                )
                valid_critical_path_weight = (
                    isinstance(raw_critical_path_weight, (int, float))
                    and not isinstance(raw_critical_path_weight, bool)
                    and math.isfinite(float(raw_critical_path_weight))
                    and float(raw_critical_path_weight) >= 0.0
                )
                if not valid_critical_path_weight:
                    raise RuntimeError(
                        "hard retention has invalid critical-path weight"
                    )
                critical_path_weight += float(raw_critical_path_weight)
            else:
                active_lease = active_by_id[lease_id]
                lease_retained_tokens = len(active_lease.blocks) * self.block_size
                logical_ttl_ms = 0.0
                remaining_horizon_ms = 0.0
                logical_ttl_known = False
            retained_tokens += lease_retained_tokens
            logical_ttl_token_ms += lease_retained_tokens * logical_ttl_ms
            remaining_horizon_token_ms += lease_retained_tokens * remaining_horizon_ms
            logical_ttl_known = (
                logical_ttl_known
                and math.isfinite(logical_ttl_token_ms)
                and math.isfinite(remaining_horizon_token_ms)
            )
        return (
            len(arrived_ids.intersection(lease_ids)),
            confirmed_pending_count,
            critical_pending_count,
            critical_path_weight,
            retained_tokens,
            logical_ttl_token_ms if logical_ttl_known else None,
            remaining_horizon_token_ms if logical_ttl_known else None,
        )

    @staticmethod
    def _hard_admission_legacy_subset_key(
        subset: ContinuumHardAdmissionSubset,
    ) -> tuple[int, int, int, int, tuple[str, ...]]:
        return (
            subset.arrived_lease_count,
            subset.counterfactual.marginal_reclaimable_blocks,
            subset.retained_tokens,
            len(subset.lease_ids),
            subset.lease_ids,
        )

    @staticmethod
    def _hard_admission_value_subset_key(
        subset: ContinuumHardAdmissionSubset,
    ) -> tuple[int, int, float, int, int, tuple[str, ...]]:
        if subset.logical_ttl_token_ms is None:
            raise ValueError("hard admission subset has no logical TTL value")
        return (
            subset.arrived_lease_count,
            subset.counterfactual.marginal_reclaimable_blocks,
            subset.logical_ttl_token_ms,
            subset.retained_tokens,
            len(subset.lease_ids),
            subset.lease_ids,
        )

    @staticmethod
    def _hard_admission_critical_subset_key(
        subset: ContinuumHardAdmissionSubset,
    ) -> tuple[int, int, float, float, float, int, int, int, tuple[str, ...]]:
        if (
            subset.logical_ttl_token_ms is None
            or subset.remaining_horizon_token_ms is None
        ):
            raise ValueError("critical-path subset has incomplete TTL metadata")
        return (
            subset.confirmed_pending_lease_count,
            subset.critical_pending_lease_count,
            subset.critical_path_weight,
            subset.remaining_horizon_token_ms,
            subset.logical_ttl_token_ms,
            subset.retained_tokens,
            subset.counterfactual.marginal_reclaimable_blocks,
            len(subset.lease_ids),
            subset.lease_ids,
        )

    @classmethod
    def _hard_admission_select_critical_subset(
        cls,
        feasible_subsets: list[ContinuumHardAdmissionSubset],
        *,
        reclaim_slack_blocks: int = 1,
    ) -> ContinuumHardAdmissionSubset:
        """Choose critical-path class before bounded admission cost."""

        if not feasible_subsets:
            raise ValueError("critical-path selection requires feasible subsets")
        min_arrived = min(subset.arrived_lease_count for subset in feasible_subsets)
        arrival_safe = [
            subset
            for subset in feasible_subsets
            if subset.arrived_lease_count == min_arrived
        ]
        min_critical_class = min(
            (
                subset.confirmed_pending_lease_count,
                subset.critical_pending_lease_count,
                subset.critical_path_weight,
            )
            for subset in arrival_safe
        )
        critical_safe = [
            subset
            for subset in arrival_safe
            if (
                subset.confirmed_pending_lease_count,
                subset.critical_pending_lease_count,
                subset.critical_path_weight,
            )
            == min_critical_class
        ]
        min_reclaim = min(
            subset.counterfactual.marginal_reclaimable_blocks
            for subset in critical_safe
        )
        near_minimal = [
            subset
            for subset in critical_safe
            if subset.counterfactual.marginal_reclaimable_blocks
            <= min_reclaim + reclaim_slack_blocks
        ]
        return min(near_minimal, key=cls._hard_admission_critical_subset_key)

    @staticmethod
    def _hard_admission_expected_loss_subset_key(
        subset: ContinuumHardAdmissionSubset,
    ) -> tuple[int, float, int, int, float, float, int, int, tuple[str, ...]]:
        if (
            subset.logical_ttl_token_ms is None
            or subset.remaining_horizon_token_ms is None
        ):
            raise ValueError("expected-loss subset has incomplete TTL metadata")
        return (
            subset.confirmed_pending_lease_count,
            subset.critical_path_weight,
            subset.critical_pending_lease_count,
            subset.counterfactual.marginal_reclaimable_blocks,
            subset.remaining_horizon_token_ms,
            subset.logical_ttl_token_ms,
            subset.retained_tokens,
            len(subset.lease_ids),
            subset.lease_ids,
        )

    @classmethod
    def _hard_admission_select_expected_loss_subset(
        cls,
        feasible_subsets: list[ContinuumHardAdmissionSubset],
    ) -> ContinuumHardAdmissionSubset:
        """Protect confirmed continuations, then minimize online expected loss."""

        if not feasible_subsets:
            raise ValueError("expected-loss selection requires feasible subsets")
        min_arrived = min(subset.arrived_lease_count for subset in feasible_subsets)
        arrival_safe = [
            subset
            for subset in feasible_subsets
            if subset.arrived_lease_count == min_arrived
        ]
        return min(arrival_safe, key=cls._hard_admission_expected_loss_subset_key)

    @classmethod
    def _hard_admission_select_adaptive_headroom_subset(
        cls,
        subset_counterfactuals: list[ContinuumHardAdmissionSubset],
        base_subset: ContinuumHardAdmissionSubset,
        *,
        max_extra_leases: int,
        max_extra_blocks: int,
        off_critical_non_confirmed_extra_only: bool = False,
    ) -> ContinuumHardAdmissionSubset:
        """Extend v5 by a bounded, low-loss release budget."""

        if max_extra_leases <= 0 or max_extra_blocks <= 0:
            return base_subset
        base_ids = frozenset(base_subset.lease_ids)
        base_reclaim = base_subset.counterfactual.marginal_reclaimable_blocks
        candidates = []
        for subset in subset_counterfactuals:
            subset_ids = frozenset(subset.lease_ids)
            extra_lease_count = len(subset_ids - base_ids)
            extra_reclaim = (
                subset.counterfactual.marginal_reclaimable_blocks - base_reclaim
            )
            if (
                base_ids < subset_ids
                and extra_lease_count <= max_extra_leases
                and 0 < extra_reclaim <= max_extra_blocks
                and subset.arrived_lease_count == base_subset.arrived_lease_count
                and subset.counterfactual.kv_admission_flip
                and (
                    not off_critical_non_confirmed_extra_only
                    or (
                        subset.confirmed_pending_lease_count
                        == base_subset.confirmed_pending_lease_count
                        and subset.critical_pending_lease_count
                        == base_subset.critical_pending_lease_count
                        and math.isclose(
                            subset.critical_path_weight,
                            base_subset.critical_path_weight,
                            rel_tol=1e-12,
                            abs_tol=1e-9,
                        )
                    )
                )
            ):
                candidates.append(subset)
        if not candidates:
            return base_subset
        return min(candidates, key=cls._hard_admission_expected_loss_subset_key)

    def _hard_admission_select_ranked_prefix_overlimit(
        self,
        *,
        request: Any,
        lease_ids: tuple[str, ...],
        decision_time: float,
        get_counterfactual: Any,
        counterfactual_kwargs: dict[str, Any],
        full_counterfactual: HardKVAdmissionCounterfactual,
        max_extra_leases: int,
        max_extra_blocks: int,
        off_critical_non_confirmed_extra_only: bool = False,
    ) -> tuple[
        ContinuumHardAdmissionSubset,
        ContinuumHardAdmissionSubset,
        tuple[str, ...],
        int,
        list[ContinuumHardAdmissionSubset],
    ]:
        """Find a bounded release prefix without changing the frozen v5 key."""

        evaluated: list[ContinuumHardAdmissionSubset] = []
        singleton_by_id: dict[str, ContinuumHardAdmissionSubset] = {}
        counterfactual_evaluations = 0

        def build_subset(
            subset_ids: tuple[str, ...],
            counterfactual: HardKVAdmissionCounterfactual,
        ) -> ContinuumHardAdmissionSubset:
            (
                arrived_count,
                confirmed_pending_count,
                critical_pending_count,
                critical_path_weight,
                retained_tokens,
                logical_ttl_value,
                remaining_horizon_value,
            ) = self._hard_admission_loss_proxies(
                subset_ids,
                decision_time=decision_time,
            )
            if logical_ttl_value is None or remaining_horizon_value is None:
                raise RuntimeError(
                    "ranked over-limit fallback requires complete v5 metadata"
                )
            return ContinuumHardAdmissionSubset(
                lease_ids=subset_ids,
                arrived_lease_count=arrived_count,
                confirmed_pending_lease_count=confirmed_pending_count,
                critical_pending_lease_count=critical_pending_count,
                critical_path_weight=critical_path_weight,
                retained_tokens=retained_tokens,
                logical_ttl_token_ms=logical_ttl_value,
                remaining_horizon_token_ms=remaining_horizon_value,
                counterfactual=counterfactual,
            )

        for lease_id in lease_ids:
            singleton_ids = (lease_id,)
            singleton_counterfactual = get_counterfactual(
                request,
                singleton_ids,
                **counterfactual_kwargs,
            )
            counterfactual_evaluations += 1
            singleton = build_subset(singleton_ids, singleton_counterfactual)
            singleton_by_id[lease_id] = singleton
            evaluated.append(singleton)

        ordered_singletons = sorted(
            singleton_by_id.values(),
            key=lambda subset: (
                subset.arrived_lease_count,
                self._hard_admission_expected_loss_subset_key(subset),
            ),
        )
        ranked_order = tuple(
            subset.lease_ids[0] for subset in ordered_singletons
        )
        prefix_ids: list[str] = []
        base_subset: ContinuumHardAdmissionSubset | None = None
        for singleton in ordered_singletons:
            prefix_ids.append(singleton.lease_ids[0])
            current_ids = tuple(prefix_ids)
            if len(current_ids) == 1:
                current = singleton
            else:
                current_counterfactual = (
                    full_counterfactual
                    if len(current_ids) == len(lease_ids)
                    else get_counterfactual(
                        request,
                        current_ids,
                        **counterfactual_kwargs,
                    )
                )
                if len(current_ids) != len(lease_ids):
                    counterfactual_evaluations += 1
                current = build_subset(current_ids, current_counterfactual)
                evaluated.append(current)
            if current.counterfactual.kv_admission_flip:
                base_subset = current
                break
        if base_subset is None:
            raise RuntimeError("ranked over-limit prefix did not restore admission")

        headroom_candidates: list[ContinuumHardAdmissionSubset] = []
        remaining_ids = tuple(
            lease_id for lease_id in ranked_order if lease_id not in base_subset.lease_ids
        )
        for extra_count in range(
            1,
            min(max_extra_leases, len(remaining_ids)) + 1,
        ):
            for extra_ids in itertools.combinations(remaining_ids, extra_count):
                candidate_ids = (*base_subset.lease_ids, *extra_ids)
                candidate_counterfactual = (
                    full_counterfactual
                    if len(candidate_ids) == len(lease_ids)
                    else get_counterfactual(
                        request,
                        candidate_ids,
                        **counterfactual_kwargs,
                    )
                )
                if len(candidate_ids) != len(lease_ids):
                    counterfactual_evaluations += 1
                candidate = build_subset(candidate_ids, candidate_counterfactual)
                headroom_candidates.append(candidate)
                evaluated.append(candidate)
        selected_subset = self._hard_admission_select_adaptive_headroom_subset(
            [base_subset, *headroom_candidates],
            base_subset,
            max_extra_leases=max_extra_leases,
            max_extra_blocks=max_extra_blocks,
            off_critical_non_confirmed_extra_only=(
                off_critical_non_confirmed_extra_only
            ),
        )
        return (
            base_subset,
            selected_subset,
            ranked_order,
            counterfactual_evaluations,
            evaluated,
        )

    @staticmethod
    def _hard_admission_criticality_blind_cost_key(
        subset: ContinuumHardAdmissionSubset,
    ) -> tuple[float, float, int, tuple[str, ...]]:
        if (
            subset.logical_ttl_token_ms is None
            or subset.remaining_horizon_token_ms is None
        ):
            raise ValueError("criticality-blind subset has incomplete TTL metadata")
        return (
            subset.remaining_horizon_token_ms,
            subset.logical_ttl_token_ms,
            subset.retained_tokens,
            subset.lease_ids,
        )

    @classmethod
    def _hard_admission_select_blind_budget_matched_subset(
        cls,
        subset_counterfactuals: list[ContinuumHardAdmissionSubset],
        aware_subset: ContinuumHardAdmissionSubset,
    ) -> tuple[ContinuumHardAdmissionSubset, int]:
        """Remove criticality while holding the aware release budget exact."""

        aware_reclaim = aware_subset.counterfactual.marginal_reclaimable_blocks
        matched = [
            subset
            for subset in subset_counterfactuals
            if subset.counterfactual.kv_admission_flip
            and subset.arrived_lease_count == aware_subset.arrived_lease_count
            and len(subset.lease_ids) == len(aware_subset.lease_ids)
            and subset.counterfactual.marginal_reclaimable_blocks == aware_reclaim
        ]
        if not matched:
            raise RuntimeError(
                "criticality-blind selector cannot recover the aware release budget"
            )
        selected = min(matched, key=cls._hard_admission_criticality_blind_cost_key)
        return selected, len(matched)

    @staticmethod
    def _hard_admission_select_blind_deficit_matched_subset(
        subset_counterfactuals: list[ContinuumHardAdmissionSubset],
        aware_subset: ContinuumHardAdmissionSubset,
    ) -> tuple[ContinuumHardAdmissionSubset, int]:
        """Drop criticality while preserving admission success and victim count."""

        matched = [
            subset
            for subset in subset_counterfactuals
            if subset.counterfactual.kv_admission_flip
            and subset.arrived_lease_count == aware_subset.arrived_lease_count
            and len(subset.lease_ids) == len(aware_subset.lease_ids)
        ]
        if not matched:
            raise RuntimeError(
                "criticality-blind selector cannot recover the aware deficit budget"
            )
        selected = min(
            matched,
            key=lambda subset: (subset.retained_tokens, subset.lease_ids),
        )
        return selected, len(matched)

    @classmethod
    def _hard_admission_select_blind_capacity_matched_subset(
        cls,
        subset_counterfactuals: list[ContinuumHardAdmissionSubset],
        aware_subset: ContinuumHardAdmissionSubset,
        *,
        reclaim_tolerance_blocks: int = (
            CRITICALITY_BLIND_CAPACITY_TOLERANCE_BLOCKS
        ),
    ) -> tuple[ContinuumHardAdmissionSubset, int, int]:
        """Intervene on victim identity within allocator-scale capacity slack."""

        if reclaim_tolerance_blocks < 0:
            raise ValueError("capacity-match tolerance must be non-negative")
        aware_reclaim = aware_subset.counterfactual.marginal_reclaimable_blocks
        matched = [
            subset
            for subset in subset_counterfactuals
            if subset.counterfactual.kv_admission_flip
            and subset.arrived_lease_count == aware_subset.arrived_lease_count
            and len(subset.lease_ids) == len(aware_subset.lease_ids)
            and abs(
                subset.counterfactual.marginal_reclaimable_blocks - aware_reclaim
            )
            <= reclaim_tolerance_blocks
        ]
        alternatives = [
            subset
            for subset in matched
            if frozenset(subset.lease_ids) != frozenset(aware_subset.lease_ids)
        ]
        if not alternatives:
            return aware_subset, len(matched), 0
        selected = min(
            alternatives,
            key=lambda subset: (
                abs(
                    subset.counterfactual.marginal_reclaimable_blocks
                    - aware_reclaim
                ),
                cls._hard_admission_criticality_blind_cost_key(subset),
            ),
        )
        return selected, len(matched), len(alternatives)

    @staticmethod
    def _hard_admission_blind_budget_matches(
        aware_subset: ContinuumHardAdmissionSubset | None,
        blind_subset: ContinuumHardAdmissionSubset | None,
    ) -> bool:
        """Check an exact release budget, including an empty no-action budget."""

        if aware_subset is None:
            return blind_subset is None
        if blind_subset is None:
            return False
        return bool(
            blind_subset.arrived_lease_count == aware_subset.arrived_lease_count
            and len(blind_subset.lease_ids) == len(aware_subset.lease_ids)
            and blind_subset.counterfactual.marginal_reclaimable_blocks
            == aware_subset.counterfactual.marginal_reclaimable_blocks
        )

    @staticmethod
    def _hard_admission_blind_deficit_matches(
        aware_subset: ContinuumHardAdmissionSubset | None,
        blind_subset: ContinuumHardAdmissionSubset | None,
    ) -> bool:
        if aware_subset is None:
            return blind_subset is None
        if blind_subset is None:
            return False
        return bool(
            blind_subset.counterfactual.kv_admission_flip
            and blind_subset.arrived_lease_count == aware_subset.arrived_lease_count
            and len(blind_subset.lease_ids) == len(aware_subset.lease_ids)
        )

    @staticmethod
    def _hard_admission_blind_capacity_matches(
        aware_subset: ContinuumHardAdmissionSubset | None,
        blind_subset: ContinuumHardAdmissionSubset | None,
        *,
        reclaim_tolerance_blocks: int = (
            CRITICALITY_BLIND_CAPACITY_TOLERANCE_BLOCKS
        ),
    ) -> bool:
        if aware_subset is None:
            return blind_subset is None
        if blind_subset is None:
            return False
        return bool(
            blind_subset.counterfactual.kv_admission_flip
            and blind_subset.arrived_lease_count == aware_subset.arrived_lease_count
            and len(blind_subset.lease_ids) == len(aware_subset.lease_ids)
            and abs(
                blind_subset.counterfactual.marginal_reclaimable_blocks
                - aware_subset.counterfactual.marginal_reclaimable_blocks
            )
            <= reclaim_tolerance_blocks
        )

    def _continuum_v6_required_free_blocks(
        self,
        *,
        request: Any,
        new_computed_blocks: KVCacheBlocks,
        num_new_local_computed_tokens: int,
        num_new_tokens: int,
        full_sequence_must_fit: bool,
        reserved_blocks: int,
        has_scheduled_reqs: bool,
    ) -> int:
        coordinator = self.kv_cache_manager.coordinator
        if (
            type(coordinator) is not UnitaryKVCacheCoordinator
            or type(coordinator.kv_cache_spec) is not FullAttentionSpec
            or len(new_computed_blocks.blocks) != 1
        ):
            raise RuntimeError(
                "Continuum v6 pressure control requires unitary FullAttention"
            )
        max_model_len = self.kv_cache_manager.max_model_len
        total_computed_tokens = min(
            int(num_new_local_computed_tokens),
            max_model_len,
        )
        block_groups = new_computed_blocks.blocks
        watermark_blocks = (
            self.kv_cache_manager.watermark_blocks
            if has_scheduled_reqs
            and request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            else 0
        )
        num_tokens_main_model = total_computed_tokens + num_new_tokens
        step_demand = coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(num_tokens_main_model, max_model_len),
            new_computed_blocks=block_groups,
            num_encoder_tokens=0,
            total_computed_tokens=total_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )
        required_free_blocks = step_demand + watermark_blocks + reserved_blocks
        if full_sequence_must_fit:
            full_num_tokens = min(request.num_tokens, max_model_len)
            full_demand = coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=block_groups,
                num_encoder_tokens=0,
                total_computed_tokens=total_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
            )
            required_free_blocks = max(
                required_free_blocks,
                full_demand + watermark_blocks,
            )
        return int(required_free_blocks)

    def _continuum_v6_free_capacity(
        self,
        *,
        candidate_block_ids: set[int],
        decision_time: float,
    ) -> tuple[set[int], tuple[Any, ...], int]:
        pool = self.kv_cache_manager.block_pool
        protections = pool.get_ttl_protections()
        protected_ids = {protection.physical_slot for protection in protections}
        free_ids: set[int] = set()
        block = pool.free_block_queue.fake_free_list_head.next_free_block
        tail = pool.free_block_queue.fake_free_list_tail
        while block is not None and block is not tail:
            free_ids.add(block.block_id)
            block = block.next_free_block
        available_ids = free_ids - protected_ids
        available_ids.update(free_ids.intersection(candidate_block_ids))
        return free_ids, protections, len(available_ids)

    def _continuum_v6_retention_by_owner(self) -> dict[str, dict[str, Any]]:
        records = list(self._continuum_program_retention.items())
        records.extend(
            (state.get("program_id"), prior)
            for state in self._continuum_request_state.values()
            for prior in (state.get("prior_retention"),)
            if isinstance(prior, dict)
        )
        result: dict[str, dict[str, Any]] = {}
        for program_id, record in records:
            owner_request_id = record.get("owner_request_id")
            if (
                record.get("continuum_v6_mode_enabled") is True
                and isinstance(owner_request_id, str)
                and owner_request_id
            ):
                result[owner_request_id] = {
                    **record,
                    "program_id": str(program_id),
                }
        return result

    def _continuum_v6_resolve_pressure(
        self,
        *,
        request: Any,
        request_queue: RequestQueue,
        new_computed_blocks: KVCacheBlocks,
        num_new_local_computed_tokens: int,
        num_new_tokens: int,
        effective_lookahead_tokens: int,
        num_external_computed_tokens: int,
        num_encoder_tokens: int,
        load_kv_async: bool,
        full_sequence_must_fit: bool,
        reserved_blocks: int,
        has_scheduled_reqs: bool,
        token_budget: int,
    ) -> None:
        if self.policy != SchedulingPolicy.PRIORITY:
            raise RuntimeError("Continuum v6 pressure control requires priority mode")
        if (
            request_queue is not self.waiting
            and request_queue is not self.skipped_waiting
        ):
            raise RuntimeError(
                "Continuum v6 pressure control requires a scheduler waiting queue"
            )
        if not request_queue or request_queue.peek_request() is not request:
            raise RuntimeError("Continuum v6 candidate is not the queue head")
        if self._select_waiting_queue_for_scheduling() is not request_queue:
            raise RuntimeError("Continuum v6 candidate is not the selected queue head")
        if self.requests.get(request.request_id) is not request:
            raise RuntimeError("Continuum v6 candidate is not scheduler-owned")
        if self.connector is not None or self.ec_connector is not None:
            raise RuntimeError("Continuum v6 pressure control excludes KV connectors")
        if (
            self.is_encoder_decoder
            or self.use_eagle
            or self.num_lookahead_tokens != 0
            or effective_lookahead_tokens != 0
            or num_external_computed_tokens != 0
            or num_encoder_tokens != 0
            or load_kv_async
            or self.lora_config is not None
            or self.fork_fanout_admission_window > 0
            or bool(self.fork_fanout_reserved_blocks)
            or reserved_blocks != 0
        ):
            raise RuntimeError("Continuum v6 pressure control scope mismatch")
        if has_scheduled_reqs is not bool(self.running):
            raise RuntimeError("Continuum v6 running-state mismatch")
        if num_new_tokens <= 0 or num_new_tokens > token_budget:
            raise RuntimeError("Continuum v6 token plan is unreachable")
        if request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            raise RuntimeError("Continuum v6 candidate has invalid status")

        decision_time = self._continuum_schedule_decision_time
        if decision_time is None:
            raise RuntimeError("Continuum v6 pressure control has no decision time")
        self.continuum_stats["continuum_v6_pressure_checks"] += 1
        required_free_blocks = self._continuum_v6_required_free_blocks(
            request=request,
            new_computed_blocks=new_computed_blocks,
            num_new_local_computed_tokens=num_new_local_computed_tokens,
            num_new_tokens=num_new_tokens,
            full_sequence_must_fit=full_sequence_must_fit,
            reserved_blocks=reserved_blocks,
            has_scheduled_reqs=has_scheduled_reqs,
        )
        candidate_block_ids = {
            block.block_id
            for blocks in new_computed_blocks.blocks
            for block in blocks
            if block.ref_cnt == 0
        }
        free_ids, protections, available_blocks = self._continuum_v6_free_capacity(
            candidate_block_ids=candidate_block_ids,
            decision_time=decision_time,
        )
        if required_free_blocks <= available_blocks or required_free_blocks > len(
            free_ids
        ):
            return

        self.continuum_stats["continuum_v6_pressure_events"] += 1
        retention_by_owner = self._continuum_v6_retention_by_owner()
        releasable_ids_by_owner: dict[str, set[int]] = {}
        for protection in protections:
            owner_request_id = protection.owner_snapshot.request_id
            if not isinstance(owner_request_id, str):
                continue
            if protection.physical_slot not in free_ids - candidate_block_ids:
                continue
            releasable_ids_by_owner.setdefault(owner_request_id, set()).add(
                protection.physical_slot
            )
        victims = sorted(
            (
                (owner_request_id, retention_by_owner[owner_request_id])
                for owner_request_id in releasable_ids_by_owner
                if owner_request_id in retention_by_owner
            ),
            key=lambda item: (
                -int(item[1].get("program_order", 0)),
                -float(item[1].get("start_mono", 0.0)),
                item[0],
            ),
        )
        pool = self.kv_cache_manager.block_pool
        target_params = self._continuum_params(request)
        target_program_id = (
            str(target_params.get("continuum_program_id", ""))
            if target_params is not None
            else ""
        )
        for owner_request_id, retention in victims:
            before = available_blocks
            victim_protections = tuple(
                sorted(
                    (
                        protection
                        for protection in pool._ttl_protections.values()
                        if protection.owner_snapshot.request_id == owner_request_id
                    ),
                    key=lambda protection: (
                        protection.physical_slot,
                        protection.allocation_generation,
                        protection.logical_block_id,
                    ),
                )
            )
            released = int(
                pool.release_ttl_protections_for_owner(
                    owner_request_id,
                    reason="continuum_v6_deadlock_victim",
                    now=decision_time,
                )
            )
            if released <= 0:
                continue
            self._account_retention_record(retention, now=decision_time)
            self.continuum_stats["continuum_v6_pressure_victims"] += 1
            self.continuum_stats["continuum_v6_pressure_released_protections"] += (
                released
            )
            _, _, available_blocks = self._continuum_v6_free_capacity(
                candidate_block_ids=candidate_block_ids,
                decision_time=decision_time,
            )
            capacity_gain_blocks = max(0, available_blocks - before)
            self.continuum_stats["continuum_v6_pressure_capacity_blocks"] += (
                capacity_gain_blocks
            )
            self._continuum_v6_pressure_action_sequence += 1
            self._record_continuum_v6_pressure_action(
                ContinuumV6PressureAction(
                    action_id=(
                        "continuum-v6-pressure-action:"
                        f"{self._continuum_v6_pressure_action_sequence}"
                    ),
                    action="release_soft_ttl_owner",
                    reason="continuum_v6_deadlock_victim",
                    decision_time=decision_time,
                    target_request_id=str(request.request_id),
                    target_program_id=target_program_id,
                    required_free_blocks=required_free_blocks,
                    available_blocks_before=before,
                    available_blocks_after=available_blocks,
                    released_owner_request_id=owner_request_id,
                    released_owner_program_id=str(retention.get("program_id", "")),
                    released_protection_count=released,
                    capacity_gain_blocks=capacity_gain_blocks,
                    victims=tuple(
                        ContinuumV6PressureVictim(
                            physical_slot=protection.physical_slot,
                            allocation_generation=(protection.allocation_generation),
                            logical_block_id=protection.logical_block_id,
                        )
                        for protection in victim_protections
                    ),
                )
            )
            if available_blocks >= required_free_blocks:
                return

        self.continuum_stats["continuum_v6_pressure_unresolved_events"] += 1
        # Let the normal allocator decide whether its fallback can admit the
        # request now or leave it queued. An unresolved soft-TTL release is an
        # admission outcome, not an engine-fatal invariant violation.
        return

    def _before_waiting_kv_allocation(
        self,
        *,
        request: Any,
        request_queue: RequestQueue,
        new_computed_blocks: KVCacheBlocks,
        num_new_local_computed_tokens: int,
        num_new_tokens: int,
        effective_lookahead_tokens: int,
        num_external_computed_tokens: int,
        num_encoder_tokens: int,
        load_kv_async: bool,
        full_sequence_must_fit: bool,
        reserved_blocks: int,
        has_scheduled_reqs: bool,
        token_budget: int,
    ) -> ContinuumHardAdmissionProbe | None:
        """Apply v6 pressure control or observe a hard-mode allocation plan."""

        params = self._continuum_params(request)
        if params is not None and self._continuum_v6_enabled(params):
            self._continuum_v6_resolve_pressure(
                request=request,
                request_queue=request_queue,
                new_computed_blocks=new_computed_blocks,
                num_new_local_computed_tokens=num_new_local_computed_tokens,
                num_new_tokens=num_new_tokens,
                effective_lookahead_tokens=effective_lookahead_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
                num_encoder_tokens=num_encoder_tokens,
                load_kv_async=load_kv_async,
                full_sequence_must_fit=full_sequence_must_fit,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=has_scheduled_reqs,
                token_budget=token_budget,
            )
            return None
        if params is None or not self._hard_admission_enabled(params):
            return None
        if not self.get_continuum_hard_scientific_status()["valid"]:
            return None
        if request.status == RequestStatus.PREEMPTED:
            return None

        try:
            pool = self.kv_cache_manager.block_pool
            lease_ids = tuple(
                sorted(lease.lease_id for lease in pool.get_hard_kv_leases())
            )
            if not lease_ids:
                return None
            if self.policy != SchedulingPolicy.PRIORITY:
                return None
            decision_time = self._continuum_schedule_decision_time
            if decision_time is None:
                raise RuntimeError("hard admission probe has no schedule decision time")
            if (
                request_queue is not self.waiting
                and request_queue is not self.skipped_waiting
            ):
                raise RuntimeError(
                    "hard admission probe requires a scheduler waiting queue"
                )
            if request.status != RequestStatus.WAITING:
                raise RuntimeError("hard admission probe candidate is still blocked")
            if not request_queue or request_queue.peek_request() is not request:
                raise RuntimeError(
                    "hard admission probe candidate is not the queue head"
                )
            if self._select_waiting_queue_for_scheduling() is not request_queue:
                raise RuntimeError(
                    "hard admission probe candidate is not the selected queue head"
                )
            if self.requests.get(request.request_id) is not request:
                raise RuntimeError(
                    "hard admission probe candidate is not scheduler-owned"
                )
            if len(self.running) >= self.max_num_running_reqs:
                raise RuntimeError("hard admission probe has no free sequence slot")
            if self.connector is not None or self.ec_connector is not None:
                raise RuntimeError("hard admission probe excludes KV connectors")
            if (
                self.is_encoder_decoder
                or self.use_eagle
                or self.num_lookahead_tokens != 0
                or effective_lookahead_tokens != 0
            ):
                raise RuntimeError(
                    "hard admission probe excludes encoder and speculation"
                )
            if num_external_computed_tokens != 0 or num_encoder_tokens != 0:
                raise RuntimeError(
                    "hard admission probe excludes external cache inputs"
                )
            if load_kv_async:
                raise RuntimeError("hard admission probe excludes async KV loads")
            if self.lora_config is not None:
                raise RuntimeError(
                    "hard admission probe excludes LoRA admission limits"
                )
            if (
                self.fork_fanout_admission_window > 0
                or self.fork_fanout_reserved_blocks
            ):
                raise RuntimeError("hard admission probe excludes fanout admission")
            if reserved_blocks != 0:
                raise RuntimeError("hard admission probe excludes block reservations")
            if has_scheduled_reqs is not bool(self.running):
                raise RuntimeError("hard admission probe running-state mismatch")
            if num_new_tokens <= 0 or num_new_tokens > token_budget:
                raise RuntimeError("hard admission probe token plan is unreachable")
            if (
                len(self._continuum_hard_admission_observations)
                >= self._continuum_hard_admission_observation_limit
            ):
                raise RuntimeError("hard admission observation limit reached")

            revocation_policy = str(
                params.get(
                    "continuum_hard_admission_policy",
                    "observe_only",
                )
            )
            if revocation_policy not in (
                "observe_only",
                "observe_selective_v1",
                "revoke_all_on_flip_v1",
                "selective_episode_v1",
                "selective_episode_v2",
                "selective_episode_v3",
                "selective_episode_v4",
                "selective_episode_v5",
                "selective_episode_v5_adaptive_headroom",
                CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
            ):
                raise ValueError("unsupported hard admission policy")
            overlimit_policy = str(
                params.get(
                    "continuum_hard_admission_overlimit_policy",
                    HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
                )
            )
            if overlimit_policy not in _HARD_ADMISSION_OVERLIMIT_POLICIES:
                raise ValueError("unsupported hard admission over-limit policy")
            episode = self._hard_admission_episode_snapshot(
                str(request.request_id),
                decision_time=decision_time,
            )
            probe_started_ns = time.perf_counter_ns()
            counterfactual_kwargs = {
                "frozen_new_computed_blocks": new_computed_blocks,
                "num_new_local_computed_tokens": (num_new_local_computed_tokens),
                "num_new_tokens": num_new_tokens,
                "num_lookahead_tokens": effective_lookahead_tokens,
                "full_sequence_must_fit": full_sequence_must_fit,
                "reserved_blocks": reserved_blocks,
                "has_scheduled_reqs": has_scheduled_reqs,
                "decision_time": decision_time,
            }
            get_counterfactual = (
                self.kv_cache_manager.get_hard_kv_admission_counterfactual
            )
            counterfactual = get_counterfactual(
                request,
                lease_ids,
                **counterfactual_kwargs,
            )

            generations = pool.allocation_generations
            prefix_hit_generations = tuple(
                (block.block_id, generations[block.block_id])
                for group in new_computed_blocks.blocks
                for block in group
            )
            selective_policy = revocation_policy in (
                "observe_selective_v1",
                "selective_episode_v1",
                "selective_episode_v2",
                "selective_episode_v3",
                "selective_episode_v4",
                "selective_episode_v5",
                "selective_episode_v5_adaptive_headroom",
                CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
            )
            subset_limit = int(params["continuum_hard_admission_subset_limit"])
            subset_enumeration_complete = selective_policy and (
                len(lease_ids) <= subset_limit
            )
            subset_counterfactuals: list[ContinuumHardAdmissionSubset] = []
            selected_subset: ContinuumHardAdmissionSubset | None = None
            legacy_selected_subset: ContinuumHardAdmissionSubset | None = None
            value_selected_subset: ContinuumHardAdmissionSubset | None = None
            critical_selected_subset: ContinuumHardAdmissionSubset | None = None
            expected_loss_selected_subset: ContinuumHardAdmissionSubset | None = None
            adaptive_headroom_selected_subset: ContinuumHardAdmissionSubset | None = (
                None
            )
            criticality_blind_selected_subset: ContinuumHardAdmissionSubset | None = (
                None
            )
            criticality_blind_matched_candidate_count = 0
            criticality_blind_alternative_candidate_count = 0
            ranked_fallback_selected = False
            ranked_fallback_order: tuple[str, ...] = ()
            ranked_fallback_evaluations = 0
            if (
                selective_policy
                and counterfactual.kv_admission_flip
                and subset_enumeration_complete
            ):
                for subset_size in range(1, len(lease_ids) + 1):
                    for raw_subset in itertools.combinations(lease_ids, subset_size):
                        subset_ids = tuple(raw_subset)
                        subset_result = (
                            counterfactual
                            if subset_ids == lease_ids
                            else get_counterfactual(
                                request,
                                subset_ids,
                                **counterfactual_kwargs,
                            )
                        )
                        (
                            arrived_count,
                            confirmed_pending_count,
                            critical_pending_count,
                            critical_path_weight,
                            retained_tokens,
                            logical_ttl_value,
                            remaining_horizon_value,
                        ) = self._hard_admission_loss_proxies(
                            subset_ids,
                            decision_time=decision_time,
                        )
                        subset_counterfactuals.append(
                            ContinuumHardAdmissionSubset(
                                lease_ids=subset_ids,
                                arrived_lease_count=arrived_count,
                                confirmed_pending_lease_count=(confirmed_pending_count),
                                critical_pending_lease_count=(critical_pending_count),
                                critical_path_weight=critical_path_weight,
                                retained_tokens=retained_tokens,
                                logical_ttl_token_ms=logical_ttl_value,
                                remaining_horizon_token_ms=(remaining_horizon_value),
                                counterfactual=subset_result,
                            )
                        )
                feasible_subsets = [
                    subset
                    for subset in subset_counterfactuals
                    if subset.counterfactual.kv_admission_flip
                ]
                if not feasible_subsets:
                    raise RuntimeError(
                        "full-set flip has no feasible exact release subset"
                    )
                legacy_selected_subset = min(
                    feasible_subsets,
                    key=self._hard_admission_legacy_subset_key,
                )
                if all(
                    subset.logical_ttl_token_ms is not None
                    for subset in feasible_subsets
                ):
                    value_selected_subset = min(
                        feasible_subsets,
                        key=self._hard_admission_value_subset_key,
                    )
                elif revocation_policy == "selective_episode_v3":
                    raise RuntimeError(
                        "value-aware hard admission requires logical TTL metadata"
                    )
                if all(
                    subset.logical_ttl_token_ms is not None
                    and subset.remaining_horizon_token_ms is not None
                    for subset in feasible_subsets
                ):
                    critical_selected_subset = (
                        self._hard_admission_select_critical_subset(
                            feasible_subsets,
                        )
                    )
                elif revocation_policy == "selective_episode_v4":
                    raise RuntimeError(
                        "critical-path hard admission requires complete TTL metadata"
                    )
                if all(
                    subset.logical_ttl_token_ms is not None
                    and subset.remaining_horizon_token_ms is not None
                    for subset in feasible_subsets
                ):
                    expected_loss_selected_subset = (
                        self._hard_admission_select_expected_loss_subset(
                            feasible_subsets,
                        )
                    )
                elif revocation_policy in (
                    "selective_episode_v5",
                    "selective_episode_v5_adaptive_headroom",
                    CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                    CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                    CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
                ):
                    raise RuntimeError(
                        "expected-loss hard admission requires complete TTL metadata"
                    )
                if (
                    revocation_policy
                    in (
                        "selective_episode_v5_adaptive_headroom",
                        CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                        CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                        CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
                    )
                    and expected_loss_selected_subset is not None
                ):
                    adaptive_headroom_selected_subset = (
                        self._hard_admission_select_adaptive_headroom_subset(
                            subset_counterfactuals,
                            expected_loss_selected_subset,
                            max_extra_leases=int(
                                params[
                                    "continuum_hard_admission_adaptive_headroom_"
                                    "max_extra_leases"
                                ]
                            ),
                            max_extra_blocks=int(
                                params[
                                    "continuum_hard_admission_adaptive_headroom_"
                                    "max_extra_blocks"
                                ]
                            ),
                            off_critical_non_confirmed_extra_only=bool(
                                params.get(
                                    "continuum_hard_admission_adaptive_headroom_"
                                    "off_critical_non_confirmed_only",
                                    False,
                                )
                            ),
                        )
                    )
                if (
                    revocation_policy in _CRITICALITY_BLIND_POLICIES
                    and adaptive_headroom_selected_subset is not None
                ):
                    if (
                        revocation_policy
                        == CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY
                    ):
                        (
                            criticality_blind_selected_subset,
                            criticality_blind_matched_candidate_count,
                            criticality_blind_alternative_candidate_count,
                        ) = self._hard_admission_select_blind_capacity_matched_subset(
                            subset_counterfactuals,
                            adaptive_headroom_selected_subset,
                        )
                    else:
                        selector = (
                            self._hard_admission_select_blind_deficit_matched_subset
                            if revocation_policy
                            == CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY
                            else self._hard_admission_select_blind_budget_matched_subset
                        )
                        (
                            criticality_blind_selected_subset,
                            criticality_blind_matched_candidate_count,
                        ) = selector(
                            subset_counterfactuals,
                            adaptive_headroom_selected_subset,
                        )
                if revocation_policy in _CRITICALITY_BLIND_POLICIES:
                    selected_subset = criticality_blind_selected_subset
                elif revocation_policy == "selective_episode_v5_adaptive_headroom":
                    selected_subset = adaptive_headroom_selected_subset
                elif revocation_policy == "selective_episode_v5":
                    selected_subset = expected_loss_selected_subset
                elif revocation_policy == "selective_episode_v4":
                    selected_subset = critical_selected_subset
                elif revocation_policy == "selective_episode_v3":
                    selected_subset = value_selected_subset
                else:
                    selected_subset = legacy_selected_subset
                self.continuum_stats["hard_admission_subset_counterfactuals"] += len(
                    subset_counterfactuals
                )
            elif (
                selective_policy
                and counterfactual.kv_admission_flip
                and not subset_enumeration_complete
                and overlimit_policy
                == HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
            ):
                (
                    expected_loss_selected_subset,
                    adaptive_headroom_selected_subset,
                    ranked_fallback_order,
                    ranked_fallback_evaluations,
                    subset_counterfactuals,
                ) = self._hard_admission_select_ranked_prefix_overlimit(
                    request=request,
                    lease_ids=lease_ids,
                    decision_time=decision_time,
                    get_counterfactual=get_counterfactual,
                    counterfactual_kwargs=counterfactual_kwargs,
                    full_counterfactual=counterfactual,
                    max_extra_leases=int(
                        params[
                            "continuum_hard_admission_adaptive_headroom_"
                            "max_extra_leases"
                        ]
                    ),
                    max_extra_blocks=int(
                        params[
                            "continuum_hard_admission_adaptive_headroom_"
                            "max_extra_blocks"
                        ]
                    ),
                    off_critical_non_confirmed_extra_only=bool(
                        params.get(
                            "continuum_hard_admission_adaptive_headroom_"
                            "off_critical_non_confirmed_only",
                            False,
                        )
                    ),
                )
                selected_subset = adaptive_headroom_selected_subset
                ranked_fallback_selected = True
                self.continuum_stats["hard_admission_subset_counterfactuals"] += len(
                    subset_counterfactuals
                )
            adaptive_headroom_extra_lease_ids = (
                tuple(
                    sorted(
                        set(adaptive_headroom_selected_subset.lease_ids)
                        - set(expected_loss_selected_subset.lease_ids)
                    )
                )
                if adaptive_headroom_selected_subset is not None
                and expected_loss_selected_subset is not None
                else ()
            )
            adaptive_reclaim = (
                adaptive_headroom_selected_subset.counterfactual.marginal_reclaimable_blocks
                if adaptive_headroom_selected_subset is not None
                else 0
            )
            immediate_reclaim = (
                expected_loss_selected_subset.counterfactual.marginal_reclaimable_blocks
                if expected_loss_selected_subset is not None
                else 0
            )
            adaptive_headroom_extra_reclaimable_blocks = max(
                0,
                adaptive_reclaim - immediate_reclaim,
            )
            criticality_aware_shadow_subset_lease_ids = (
                adaptive_headroom_selected_subset.lease_ids
                if adaptive_headroom_selected_subset is not None
                else ()
            )
            criticality_aware_shadow_reclaimable_blocks = (
                adaptive_headroom_selected_subset.counterfactual.marginal_reclaimable_blocks
                if adaptive_headroom_selected_subset is not None
                else 0
            )
            criticality_blind_budget_matched_subset_lease_ids = (
                criticality_blind_selected_subset.lease_ids
                if criticality_blind_selected_subset is not None
                else ()
            )
            criticality_blind_budget_matched_reclaimable_blocks = (
                criticality_blind_selected_subset.counterfactual.marginal_reclaimable_blocks
                if criticality_blind_selected_subset is not None
                else 0
            )
            criticality_blind_budget_match = (
                self._hard_admission_blind_budget_matches(
                    adaptive_headroom_selected_subset,
                    criticality_blind_selected_subset,
                )
            )
            criticality_blind_deficit_match = (
                self._hard_admission_blind_deficit_matches(
                    adaptive_headroom_selected_subset,
                    criticality_blind_selected_subset,
                )
            )
            criticality_blind_capacity_match = (
                self._hard_admission_blind_capacity_matches(
                    adaptive_headroom_selected_subset,
                    criticality_blind_selected_subset,
                )
            )
            criticality_blind_capacity_block_delta = (
                criticality_blind_budget_matched_reclaimable_blocks
                - criticality_aware_shadow_reclaimable_blocks
            )
            criticality_blind_forced_alternative = bool(
                revocation_policy == CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY
                and criticality_blind_alternative_candidate_count > 0
                and criticality_blind_selected_subset is not None
                and adaptive_headroom_selected_subset is not None
                and frozenset(criticality_blind_selected_subset.lease_ids)
                != frozenset(adaptive_headroom_selected_subset.lease_ids)
            )
            criticality_blind_critical_tuple_contrast = bool(
                criticality_blind_selected_subset is not None
                and adaptive_headroom_selected_subset is not None
                and (
                    criticality_blind_selected_subset.confirmed_pending_lease_count,
                    criticality_blind_selected_subset.critical_path_weight,
                    criticality_blind_selected_subset.critical_pending_lease_count,
                )
                != (
                    adaptive_headroom_selected_subset.confirmed_pending_lease_count,
                    adaptive_headroom_selected_subset.critical_path_weight,
                    adaptive_headroom_selected_subset.critical_pending_lease_count,
                )
            )
            criticality_blind_matching_contract = (
                "same_admission_flip_arrived_count_and_victim_count"
                if revocation_policy == CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY
                else (
                    "same_admission_flip_arrived_count_victim_count_and_"
                    "reclaimed_blocks_within_two"
                )
                if revocation_policy == CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY
                else "exact_arrived_count_victim_count_and_reclaimed_blocks"
                if revocation_policy == CRITICALITY_BLIND_BUDGET_MATCHED_POLICY
                else None
            )
            criticality_blind_victim_contrast = bool(
                (
                    criticality_blind_deficit_match
                    if revocation_policy
                    == CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY
                    else criticality_blind_capacity_match
                    if revocation_policy
                    == CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY
                    else criticality_blind_budget_match
                )
                and frozenset(criticality_blind_budget_matched_subset_lease_ids)
                != frozenset(criticality_aware_shadow_subset_lease_ids)
            )
            if (
                revocation_policy == CRITICALITY_BLIND_BUDGET_MATCHED_POLICY
                and not criticality_blind_budget_match
            ):
                raise RuntimeError(
                    "criticality-blind action does not match the aware release budget"
                )
            if (
                revocation_policy == CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY
                and not criticality_blind_deficit_match
            ):
                raise RuntimeError(
                    "criticality-blind action does not match the aware deficit"
                )
            if (
                revocation_policy == CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY
                and not criticality_blind_capacity_match
            ):
                raise RuntimeError(
                    "criticality-blind action exceeds the aware capacity band"
                )
            revocation_applied = False
            progress_fallback_applied = False
            ranked_fallback_applied = False
            release_overshoot_blocks = 0
            revoked_lease_ids: tuple[str, ...] = ()
            revoked_marginal_reclaimable_blocks = 0
            release_ids: tuple[str, ...] = ()
            release_counterfactual: HardKVAdmissionCounterfactual | None = None
            release_reason = "admission_flip_revocation"
            if revocation_policy == "revoke_all_on_flip_v1" and (
                counterfactual.kv_admission_flip
            ):
                release_ids = lease_ids
                release_counterfactual = counterfactual
            elif revocation_policy in (
                "selective_episode_v1",
                "selective_episode_v2",
                "selective_episode_v3",
                "selective_episode_v4",
                "selective_episode_v5",
                "selective_episode_v5_adaptive_headroom",
                CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
            ) and (
                int(episode["attempts"])
                >= int(params["continuum_hard_admission_episode_min_attempts"])
                and float(episode["blocked_ms"])
                >= float(params["continuum_hard_admission_episode_min_blocked_ms"])
            ):
                if selected_subset is not None:
                    release_ids = selected_subset.lease_ids
                    release_counterfactual = selected_subset.counterfactual
                    release_reason = "admission_episode_selective_revocation"
                elif (
                    revocation_policy
                    in (
                        "selective_episode_v2",
                        "selective_episode_v3",
                        "selective_episode_v4",
                        "selective_episode_v5",
                        "selective_episode_v5_adaptive_headroom",
                        CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                        CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                        CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
                    )
                    and counterfactual.kv_admission_flip
                    and not subset_enumeration_complete
                ):
                    release_ids = lease_ids
                    release_counterfactual = counterfactual
                    release_reason = "admission_episode_progress_fallback"
                    progress_fallback_applied = True
            if release_ids:
                assert release_counterfactual is not None
                release = self._release_continuum_hard_leases(
                    release_ids,
                    reason=release_reason,
                    now=decision_time,
                )
                if release is None:
                    raise RuntimeError("hard admission action released no leases")
                if (
                    release.released_lease_ids != release_ids
                    or release.marginal_reclaimable_blocks
                    != release_counterfactual.marginal_reclaimable_blocks
                    or release.free_blocks_before
                    != release_counterfactual.free_blocks_now
                    or release.free_blocks_after
                    != release_counterfactual.free_blocks_after
                ):
                    raise RuntimeError(
                        "hard admission action disagrees with counterfactual"
                    )
                revocation_applied = True
                revoked_lease_ids = release.released_lease_ids
                revoked_marginal_reclaimable_blocks = (
                    release.marginal_reclaimable_blocks
                )
                release_overshoot_blocks = max(
                    0,
                    release.marginal_reclaimable_blocks
                    - self._hard_admission_required_reclaim_blocks(counterfactual),
                )
                self.continuum_stats["hard_admission_action_events"] += 1
                self.continuum_stats["hard_admission_action_leases"] += len(
                    release.released_lease_ids
                )
                self.continuum_stats["hard_admission_action_reclaimed_blocks"] += (
                    release.marginal_reclaimable_blocks
                )
                if (
                    revocation_policy
                    in (
                        "selective_episode_v5_adaptive_headroom",
                        CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
                        CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
                        CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
                    )
                    and expected_loss_selected_subset is not None
                    and adaptive_headroom_selected_subset is not None
                    and adaptive_headroom_selected_subset.lease_ids
                    != expected_loss_selected_subset.lease_ids
                ):
                    self.continuum_stats["hard_admission_adaptive_headroom_events"] += 1
                    self.continuum_stats[
                        "hard_admission_adaptive_headroom_extra_leases"
                    ] += len(adaptive_headroom_extra_lease_ids)
                    self.continuum_stats[
                        "hard_admission_adaptive_headroom_extra_blocks"
                    ] += adaptive_headroom_extra_reclaimable_blocks
                if revocation_policy in _CRITICALITY_BLIND_POLICIES:
                    self.continuum_stats[
                        "hard_admission_criticality_blind_actions"
                    ] += 1
                    self.continuum_stats[
                        "hard_admission_criticality_blind_matched_candidates"
                    ] += criticality_blind_matched_candidate_count
                    contrast_counter = (
                        "hard_admission_criticality_blind_victim_contrasts"
                        if criticality_blind_victim_contrast
                        else "hard_admission_criticality_blind_no_contrasts"
                    )
                    self.continuum_stats[contrast_counter] += 1
                if progress_fallback_applied:
                    self.continuum_stats["hard_admission_progress_fallback_events"] += 1
                if ranked_fallback_selected:
                    ranked_fallback_applied = True
                    self.continuum_stats[
                        "hard_admission_ranked_fallback_events"
                    ] += 1
                    self.continuum_stats[
                        "hard_admission_ranked_fallback_leases"
                    ] += len(release.released_lease_ids)
                    self.continuum_stats[
                        "hard_admission_ranked_fallback_reclaimed_blocks"
                    ] += release.marginal_reclaimable_blocks
                    self.continuum_stats[
                        "hard_admission_ranked_fallback_evaluations"
                    ] += ranked_fallback_evaluations
                    self.continuum_stats[
                        "hard_admission_ranked_fallback_overshoot_blocks"
                    ] += release_overshoot_blocks
            probe_duration_ns = time.perf_counter_ns() - probe_started_ns
            self.continuum_stats["hard_admission_probe_duration_ns"] += (
                probe_duration_ns
            )
            self._continuum_hard_admission_sequence += 1
            probe = ContinuumHardAdmissionProbe(
                attempt_id=(
                    f"{self.current_step}:{self._continuum_hard_admission_sequence}:"
                    f"{request.request_id}"
                ),
                request_id=str(request.request_id),
                scheduler_step=int(self.current_step),
                decision_time=decision_time,
                selection_scope=(
                    (
                        f"exact_subsets_up_to_{subset_limit}_then_frozen_v5_"
                        "ranked_prefix_with_bounded_headroom"
                    )
                    if overlimit_policy
                    == HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_"
                        "full_release_progress_fallback"
                    )
                    if revocation_policy == "selective_episode_v2"
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_value_"
                        "tiebreak_and_full_release_progress_fallback"
                    )
                    if revocation_policy == "selective_episode_v3"
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_critical_"
                        "path_class_before_plus_one_reclaim_band_and_full_"
                        "release_progress_fallback"
                    )
                    if revocation_policy == "selective_episode_v4"
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_confirmed_"
                        "continuation_guard_then_online_expected_loss_and_full_"
                        "release_progress_fallback"
                    )
                    if revocation_policy == "selective_episode_v5"
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_frozen_v5_"
                        "ranking_plus_bounded_headroom_budget_matched_"
                        "criticality_blind_cost_ranking"
                    )
                    if revocation_policy == CRITICALITY_BLIND_BUDGET_MATCHED_POLICY
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_frozen_v5_"
                        "ranking_plus_bounded_headroom_deficit_matched_"
                        "recompute_cost_only_ranking"
                    )
                    if revocation_policy == CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_frozen_v5_"
                        "ranking_plus_bounded_headroom_capacity_within_two_"
                        "block_and_alternative_identity_when_available"
                    )
                    if revocation_policy == CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY
                    else (
                        f"exact_subsets_up_to_{subset_limit}_with_frozen_v5_"
                        "ranking_plus_one_unarrived_lease_and_128_"
                        "extra_block_headroom"
                    )
                    if revocation_policy == "selective_episode_v5_adaptive_headroom"
                    else f"exact_subsets_up_to_{subset_limit}"
                    if selective_policy
                    else "all_active_hard_leases"
                ),
                lease_ids=lease_ids,
                token_budget=token_budget,
                num_new_local_computed_tokens=num_new_local_computed_tokens,
                num_new_tokens=num_new_tokens,
                prefix_hit_generations=prefix_hit_generations,
                episode_id=str(episode["episode_id"]),
                episode_attempt_index=int(episode["attempts"]),
                episode_start_time=float(episode["start_time"]),
                episode_blocked_ms=float(episode["blocked_ms"]),
                waiting_queue_depth=len(request_queue),
                required_reclaim_blocks=(
                    self._hard_admission_required_reclaim_blocks(counterfactual)
                ),
                probe_duration_ns=probe_duration_ns,
                subset_enumeration_complete=subset_enumeration_complete,
                subset_counterfactuals=tuple(subset_counterfactuals),
                selected_subset_lease_ids=(
                    selected_subset.lease_ids if selected_subset is not None else ()
                ),
                legacy_selected_subset_lease_ids=(
                    legacy_selected_subset.lease_ids
                    if legacy_selected_subset is not None
                    else ()
                ),
                ttl_value_selected_subset_lease_ids=(
                    value_selected_subset.lease_ids
                    if value_selected_subset is not None
                    else ()
                ),
                critical_path_selected_subset_lease_ids=(
                    critical_selected_subset.lease_ids
                    if critical_selected_subset is not None
                    else ()
                ),
                expected_loss_selected_subset_lease_ids=(
                    expected_loss_selected_subset.lease_ids
                    if expected_loss_selected_subset is not None
                    else ()
                ),
                adaptive_headroom_selected_subset_lease_ids=(
                    adaptive_headroom_selected_subset.lease_ids
                    if adaptive_headroom_selected_subset is not None
                    else ()
                ),
                adaptive_headroom_extra_lease_ids=(adaptive_headroom_extra_lease_ids),
                adaptive_headroom_extra_reclaimable_blocks=(
                    adaptive_headroom_extra_reclaimable_blocks
                ),
                criticality_aware_shadow_subset_lease_ids=(
                    criticality_aware_shadow_subset_lease_ids
                ),
                criticality_aware_shadow_reclaimable_blocks=(
                    criticality_aware_shadow_reclaimable_blocks
                ),
                criticality_blind_budget_matched_subset_lease_ids=(
                    criticality_blind_budget_matched_subset_lease_ids
                ),
                criticality_blind_budget_matched_reclaimable_blocks=(
                    criticality_blind_budget_matched_reclaimable_blocks
                ),
                criticality_blind_budget_matched_candidate_count=(
                    criticality_blind_matched_candidate_count
                ),
                criticality_blind_budget_match=criticality_blind_budget_match,
                criticality_blind_deficit_match=criticality_blind_deficit_match,
                criticality_blind_capacity_match=(
                    criticality_blind_capacity_match
                ),
                criticality_blind_capacity_tolerance_blocks=(
                    CRITICALITY_BLIND_CAPACITY_TOLERANCE_BLOCKS
                ),
                criticality_blind_capacity_block_delta=(
                    criticality_blind_capacity_block_delta
                ),
                criticality_blind_alternative_candidate_count=(
                    criticality_blind_alternative_candidate_count
                ),
                criticality_blind_forced_alternative=(
                    criticality_blind_forced_alternative
                ),
                criticality_blind_critical_tuple_contrast=(
                    criticality_blind_critical_tuple_contrast
                ),
                criticality_blind_matching_contract=(
                    criticality_blind_matching_contract
                ),
                criticality_blind_victim_contrast=(criticality_blind_victim_contrast),
                counterfactual=counterfactual,
                revocation_policy=revocation_policy,
                overlimit_policy=overlimit_policy,
                revocation_applied=revocation_applied,
                progress_fallback_applied=progress_fallback_applied,
                ranked_fallback_applied=ranked_fallback_applied,
                ranked_fallback_order=ranked_fallback_order,
                ranked_fallback_evaluations=ranked_fallback_evaluations,
                release_overshoot_blocks=release_overshoot_blocks,
                revoked_lease_ids=revoked_lease_ids,
                revoked_marginal_reclaimable_blocks=(
                    revoked_marginal_reclaimable_blocks
                ),
            )
            self.continuum_stats["hard_admission_probes"] += 1
            return probe
        except Exception as exc:
            self._record_hard_policy_failure(
                request,
                stage="admission_counterfactual_pre",
                error=exc,
            )
            return None

    def _after_waiting_kv_allocation(
        self,
        probe: object | None,
        *,
        request: Any,
        allocated: bool,
        error: BaseException | None,
    ) -> None:
        """Pair a live probe with the matching allocator outcome."""

        if probe is None:
            return
        if not isinstance(probe, ContinuumHardAdmissionProbe):
            self._continuum_hard_admission_episodes.pop(str(request.request_id), None)
            self._record_hard_policy_failure(
                request,
                stage="admission_counterfactual_post",
                error=RuntimeError("hard admission probe type mismatch"),
            )
            return

        if error is not None:
            outcome = "error"
            prediction_consistent = False
        else:
            outcome = "admitted" if allocated else "kv_blocked"
            expected_feasible = (
                probe.counterfactual.feasible_after
                if probe.revocation_applied
                else probe.counterfactual.feasible_now
            )
            prediction_consistent = expected_feasible is allocated
        request_id = str(request.request_id)
        if outcome == "kv_blocked" and probe.request_id == request_id:
            state = self._continuum_request_state.get(request.request_id)
            if state is not None and not bool(state.get("first_admission_seen", False)):
                state["kv_blocked_before_first_admission"] = True
        if outcome != "kv_blocked":
            self._continuum_hard_admission_episodes.pop(request_id, None)
        observation = ContinuumHardAdmissionObservation(
            probe=probe,
            actual_outcome=outcome,
            prediction_consistent=prediction_consistent,
        )
        self._continuum_hard_admission_observations.append(observation)
        self.continuum_stats["hard_admission_observations"] += 1
        counterfactual = probe.counterfactual
        self.continuum_stats["hard_admission_marginal_reclaimable_blocks"] += (
            counterfactual.marginal_reclaimable_blocks
        )
        self.continuum_stats["hard_admission_candidate_overlap_blocks"] += (
            counterfactual.candidate_overlap_blocks
        )
        self.continuum_stats["hard_admission_effective_capacity_gain_blocks"] += (
            counterfactual.effective_capacity_gain
        )
        if outcome == "kv_blocked":
            self.continuum_stats["hard_admission_actual_kv_blocked"] += 1
        if counterfactual.kv_admission_flip:
            self.continuum_stats["hard_admission_flips"] += 1
            if outcome == "kv_blocked":
                self.continuum_stats["hard_admission_flip_actual_kv_blocked"] += 1
            if probe.revocation_applied and outcome == "admitted":
                self.continuum_stats[
                    "hard_admission_flip_admitted_after_revocation"
                ] += 1
            self._continuum_hard_last_admission_flip = {
                "attempt_id": probe.attempt_id,
                "request_id": probe.request_id,
                "scheduler_step": probe.scheduler_step,
                "episode_id": probe.episode_id,
                "episode_attempt_index": probe.episode_attempt_index,
                "episode_blocked_ms": probe.episode_blocked_ms,
                "waiting_queue_depth": probe.waiting_queue_depth,
                "required_reclaim_blocks": probe.required_reclaim_blocks,
                "probe_duration_ns": probe.probe_duration_ns,
                "lease_count": len(probe.lease_ids),
                "subset_enumeration_complete": (probe.subset_enumeration_complete),
                "selected_subset_lease_ids": (probe.selected_subset_lease_ids),
                "legacy_selected_subset_lease_ids": (
                    probe.legacy_selected_subset_lease_ids
                ),
                "ttl_value_selected_subset_lease_ids": (
                    probe.ttl_value_selected_subset_lease_ids
                ),
                "critical_path_selected_subset_lease_ids": (
                    probe.critical_path_selected_subset_lease_ids
                ),
                "expected_loss_selected_subset_lease_ids": (
                    probe.expected_loss_selected_subset_lease_ids
                ),
                "adaptive_headroom_selected_subset_lease_ids": (
                    probe.adaptive_headroom_selected_subset_lease_ids
                ),
                "adaptive_headroom_extra_lease_ids": (
                    probe.adaptive_headroom_extra_lease_ids
                ),
                "adaptive_headroom_extra_reclaimable_blocks": (
                    probe.adaptive_headroom_extra_reclaimable_blocks
                ),
                "criticality_aware_shadow_subset_lease_ids": (
                    probe.criticality_aware_shadow_subset_lease_ids
                ),
                "criticality_aware_shadow_reclaimable_blocks": (
                    probe.criticality_aware_shadow_reclaimable_blocks
                ),
                "criticality_blind_budget_matched_subset_lease_ids": (
                    probe.criticality_blind_budget_matched_subset_lease_ids
                ),
                "criticality_blind_budget_matched_reclaimable_blocks": (
                    probe.criticality_blind_budget_matched_reclaimable_blocks
                ),
                "criticality_blind_budget_matched_candidate_count": (
                    probe.criticality_blind_budget_matched_candidate_count
                ),
                "criticality_blind_budget_match": (
                    probe.criticality_blind_budget_match
                ),
                "criticality_blind_deficit_match": (
                    probe.criticality_blind_deficit_match
                ),
                "criticality_blind_capacity_match": (
                    probe.criticality_blind_capacity_match
                ),
                "criticality_blind_capacity_tolerance_blocks": (
                    probe.criticality_blind_capacity_tolerance_blocks
                ),
                "criticality_blind_capacity_block_delta": (
                    probe.criticality_blind_capacity_block_delta
                ),
                "criticality_blind_alternative_candidate_count": (
                    probe.criticality_blind_alternative_candidate_count
                ),
                "criticality_blind_forced_alternative": (
                    probe.criticality_blind_forced_alternative
                ),
                "criticality_blind_critical_tuple_contrast": (
                    probe.criticality_blind_critical_tuple_contrast
                ),
                "criticality_blind_matching_contract": (
                    probe.criticality_blind_matching_contract
                ),
                "criticality_blind_victim_contrast": (
                    probe.criticality_blind_victim_contrast
                ),
                "marginal_reclaimable_blocks": (
                    counterfactual.marginal_reclaimable_blocks
                ),
                "candidate_overlap_blocks": (counterfactual.candidate_overlap_blocks),
                "effective_capacity_gain_blocks": (
                    counterfactual.effective_capacity_gain
                ),
                "free_blocks_now": counterfactual.free_blocks_now,
                "free_blocks_after": counterfactual.free_blocks_after,
                "blocking_gates_now": counterfactual.blocking_gates_now,
                "blocking_gates_after": counterfactual.blocking_gates_after,
                "actual_outcome": outcome,
                "prediction_consistent": prediction_consistent,
                "revocation_policy": probe.revocation_policy,
                "overlimit_policy": probe.overlimit_policy,
                "revocation_applied": probe.revocation_applied,
                "progress_fallback_applied": (probe.progress_fallback_applied),
                "ranked_fallback_applied": probe.ranked_fallback_applied,
                "ranked_fallback_order": probe.ranked_fallback_order,
                "ranked_fallback_evaluations": (
                    probe.ranked_fallback_evaluations
                ),
                "release_overshoot_blocks": probe.release_overshoot_blocks,
                "revoked_lease_count": len(probe.revoked_lease_ids),
                "revoked_marginal_reclaimable_blocks": (
                    probe.revoked_marginal_reclaimable_blocks
                ),
            }
        if not prediction_consistent:
            self.continuum_stats["hard_admission_prediction_mismatches"] += 1
            mismatch = (
                error
                if isinstance(error, Exception)
                else RuntimeError("hard admission prediction disagrees with allocation")
            )
            self._record_hard_policy_failure(
                request,
                stage="admission_counterfactual_post",
                error=mismatch,
            )

    def take_continuum_hard_admission_observations(
        self,
    ) -> tuple[ContinuumHardAdmissionObservation, ...]:
        """Drain live admission observations in allocation-attempt order."""

        observations = tuple(self._continuum_hard_admission_observations)
        self._continuum_hard_admission_observations.clear()
        return observations

    def take_continuum_hard_lease_events(self):
        """Compatibility view of the scheduler-owned canonical event drain."""

        return self.take_continuum_hard_lease_event_batch().events

    def _release_continuum_hard_leases(
        self,
        lease_ids: tuple[str, ...],
        *,
        reason: str,
        now: float,
    ) -> HardKVLeaseRelease | None:
        if not lease_ids:
            return None
        release = self.kv_cache_manager.block_pool.release_hard_kv_leases(
            lease_ids,
            reason=reason,
            now=now,
        )
        active_after = {
            lease.lease_id
            for lease in self.kv_cache_manager.block_pool.get_hard_kv_leases()
        }
        stale_retention_keys = [
            key
            for key, retention in self._continuum_hard_retention.items()
            if retention.get("lease_id") not in active_after
        ]
        for key in stale_retention_keys:
            retention = self._continuum_hard_retention.pop(key, None)
            if retention is not None:
                self._account_retention_record(retention, now=now)
        self._continuum_hard_recovery_lease_ids.intersection_update(active_after)
        for state in self._continuum_request_state.values():
            lease_id = state.get("hard_prior_lease_id")
            if isinstance(lease_id, str) and lease_id not in active_after:
                state["hard_prior_lease_id"] = None
                state["hard_prior_released"] = True
        live_request_ids = set(getattr(self, "requests", {}))
        terminal_request_ids = [
            request_id
            for request_id, state in self._continuum_request_state.items()
            if request_id not in live_request_ids
            and not isinstance(state.get("hard_prior_lease_id"), str)
        ]
        for request_id in terminal_request_ids:
            self._continuum_request_state.pop(request_id, None)
            self._continuum_arrivals.pop(request_id, None)
        return release

    def _release_all_continuum_hard_leases(
        self,
        *,
        reason: str,
        now: float,
    ) -> HardKVLeaseRelease | None:
        lease_ids = tuple(
            lease.lease_id
            for lease in self.kv_cache_manager.block_pool.get_hard_kv_leases()
        )
        return self._release_continuum_hard_leases(
            lease_ids,
            reason=reason,
            now=now,
        )

    def reset_prefix_cache(
        self,
        reset_running_requests: bool = False,
        reset_connector: bool = False,
    ) -> bool:
        self._release_all_continuum_hard_leases(
            reason="prefix_cache_reset",
            now=time.monotonic(),
        )
        return super().reset_prefix_cache(
            reset_running_requests=reset_running_requests,
            reset_connector=reset_connector,
        )

    def shutdown(self) -> None:
        self._release_all_continuum_hard_leases(
            reason="scheduler_shutdown",
            now=time.monotonic(),
        )
        try:
            super().shutdown()
        finally:
            self._continuum_request_state.clear()
            self._continuum_arrivals.clear()
            self._continuum_hard_admission_episodes.clear()

    def _claim_prior_on_arrival(
        self,
        *,
        params: dict[str, Any],
        prior: dict[str, Any] | None,
        now: float,
    ) -> int:
        if (
            prior is None
            or int(params.get("continuum_turn_index", 0)) <= 0
            or not bool(params.get("continuum_arrival_claim_enabled", False))
        ):
            return 0
        owner_request_id = prior.get("owner_request_id")
        if not isinstance(owner_request_id, str) or not owner_request_id:
            return 0
        return int(
            self.kv_cache_manager.block_pool.claim_ttl_protections_for_arrival(
                owner_request_id,
                max_hold_ms=float(params.get("continuum_arrival_claim_max_ms", 1000.0)),
                now=now,
            )
        )

    def _release_arrival_claim(
        self,
        state: dict[str, Any],
        *,
        reason: str,
        now: float,
    ) -> int:
        if int(state.get("arrival_claimed_blocks", 0)) <= 0:
            return 0
        prior = state.get("prior_retention")
        owner_request_id = (
            prior.get("owner_request_id") if isinstance(prior, dict) else None
        )
        if not isinstance(owner_request_id, str) or not owner_request_id:
            return 0
        return int(
            self.kv_cache_manager.block_pool.release_ttl_arrival_claim(
                owner_request_id,
                reason=reason,
                now=now,
            )
        )

    @staticmethod
    def _protected_block_count(params: dict[str, Any]) -> int:
        block_ids = {
            int(block_id)
            for intent in params.get("kv_policy_intents") or ()
            if isinstance(intent, dict) and intent.get("action") == "keep_gpu_protected"
            for block_id in intent.get("logical_block_ids") or ()
        }
        return len(block_ids)

    @staticmethod
    def _retention_record_block_ms(
        retention: dict[str, Any],
        *,
        now: float,
    ) -> float:
        start = float(retention["start_mono"])
        deadline = float(retention["deadline_mono"])
        terminal = float(retention.get("retention_terminal_mono", now))
        end = min(now, deadline, terminal)
        return max(0.0, end - start) * 1000.0 * int(retention["block_count"])

    def _account_retention_record(
        self,
        retention: dict[str, Any],
        *,
        now: float,
    ) -> float:
        if retention.get("retained_block_ms_accounted") is True:
            return 0.0
        block_ms = self._retention_record_block_ms(retention, now=now)
        retention["retention_terminal_mono"] = now
        retention["retained_block_ms_accounted"] = True
        retention["retained_block_ms"] = block_ms
        kind = "hard" if retention.get("kind") == "hard" else "soft"
        self.continuum_stats["retained_block_ms"] = (
            float(self.continuum_stats.get("retained_block_ms", 0.0)) + block_ms
        )
        kind_key = f"{kind}_retained_block_ms"
        self.continuum_stats[kind_key] = (
            float(self.continuum_stats.get(kind_key, 0.0)) + block_ms
        )
        return block_ms

    def _retained_block_ms_snapshot(self, now: float) -> dict[str, float]:
        records = [
            *self._continuum_hard_retention.values(),
            *self._continuum_program_retention.values(),
            *(
                prior
                for state in self._continuum_request_state.values()
                for prior in (state.get("prior_retention"),)
                if isinstance(prior, dict)
            ),
        ]
        live_by_kind = {"hard": 0.0, "soft": 0.0}
        seen: set[int] = set()
        for retention in records:
            identity = id(retention)
            if identity in seen or retention.get("retained_block_ms_accounted") is True:
                continue
            seen.add(identity)
            kind = "hard" if retention.get("kind") == "hard" else "soft"
            live_by_kind[kind] += self._retention_record_block_ms(
                retention,
                now=now,
            )
        settled_hard = float(self.continuum_stats["hard_retained_block_ms"])
        settled_soft = float(self.continuum_stats["soft_retained_block_ms"])
        return {
            "settled_hard_block_ms": settled_hard,
            "settled_soft_block_ms": settled_soft,
            "live_hard_block_ms": live_by_kind["hard"],
            "live_soft_block_ms": live_by_kind["soft"],
            "hard_block_ms": settled_hard + live_by_kind["hard"],
            "soft_block_ms": settled_soft + live_by_kind["soft"],
            "total_block_ms": (
                settled_hard
                + settled_soft
                + live_by_kind["hard"]
                + live_by_kind["soft"]
            ),
        }

    def _settle_prior_retention(
        self,
        prior: dict[str, Any] | None,
        *,
        arrival_mono: float,
        initial_cached_tokens: int,
    ) -> tuple[str, dict[str, Any] | None]:
        if prior is None:
            return "unprotected", None
        start = float(prior["start_mono"])
        deadline = float(prior["deadline_mono"])
        block_count = int(prior["block_count"])
        block_ms = max(0.0, min(arrival_mono, deadline) - start) * 1000.0
        block_ms *= block_count
        self._account_retention_record(prior, now=arrival_mono)
        self.continuum_stats["pinned_block_ms"] += block_ms
        if initial_cached_tokens > 0:
            outcome = "reused"
            self.continuum_stats["reuse_unpins"] += 1
            self.continuum_stats["reuse_pinned_block_ms"] += block_ms
        elif arrival_mono > deadline:
            outcome = "expired"
            self.continuum_stats["expired_unpins"] += 1
            self.continuum_stats["expired_pinned_block_ms"] += block_ms
        else:
            outcome = "forced"
            self.continuum_stats["forced_unpins"] += 1
            self.continuum_stats["forced_pinned_block_ms"] += block_ms
        return outcome, {
            "reason": outcome,
            "retained_tokens": int(prior["retained_tokens"]),
            "turn_index": int(prior["turn_index"]),
            "pinned_block_ms": round(block_ms, 6),
        }
