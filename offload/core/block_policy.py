"""v3.4 BlockPolicy aggregation and independent versioning."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from offload.core.identity import CacheBlockKey
from offload.core.segment_binding import (
    BindingState,
    RetentionClass,
    SegmentBinding,
    SegmentMeta,
    TaskTier,
    highest_current_workflow_tier,
    strongest_retention_class,
)
from offload.core.ttl_lease import TTLLeaseTable


class OffloadEligibility(str, Enum):
    NOT_ELIGIBLE = "NOT_ELIGIBLE"
    ELIGIBLE_LOW = "ELIGIBLE_LOW"
    ELIGIBLE_HIGH = "ELIGIBLE_HIGH"


class RestorePriority(str, Enum):
    NONE = "NONE"
    PREFETCH = "PREFETCH"
    REQUIRED_NOW = "REQUIRED_NOW"


class ReclaimClass(str, Enum):
    NONE = "NONE"
    DUPLICATE_CLEANUP = "DUPLICATE_CLEANUP"
    CACHE_EVICTABLE = "CACHE_EVICTABLE"
    SEMANTIC_DEAD = "SEMANTIC_DEAD"


@dataclass(frozen=True)
class BlockPolicy:
    cache_block_key: CacheBlockKey
    block_policy_version: int
    policy_fingerprint: str
    active_binding_count: int
    active_owner_count: int
    required_now: bool
    effective_tier: TaskTier
    retention_class: RetentionClass
    has_active_lease: bool
    effective_deadline_mono: float | None
    next_use_lower_bound: float | None
    next_use_estimate: float | None
    has_unknown_next_use: bool
    aggregated_next_use_confidence: float
    offload_eligibility: OffloadEligibility
    restore_priority: RestorePriority
    reclaim_class: ReclaimClass


class BlockPolicyResolver:
    """Aggregates active bindings, SegmentMeta, and TTLLease into BlockPolicy."""

    def __init__(self) -> None:
        self._versions: dict[CacheBlockKey, int] = {}
        self._fingerprints: dict[CacheBlockKey, str] = {}

    def resolve(
        self,
        cache_block_key: CacheBlockKey,
        *,
        bindings: list[SegmentBinding],
        segments_by_id: dict[str, SegmentMeta],
        lease_table: TTLLeaseTable,
    ) -> BlockPolicy:
        active_bindings = [
            binding
            for binding in bindings
            if binding.is_active and cache_block_key in binding.cache_block_keys
        ]
        active_segments = [
            segments_by_id[binding.segment_id]
            for binding in active_bindings
            if binding.segment_id in segments_by_id
        ]
        has_active_lease = lease_table.has_active_lease(cache_block_key)
        effective_deadline = lease_table.effective_deadline(cache_block_key)
        required_now = any(
            binding.state == BindingState.REQUIRED for binding in active_bindings
        )
        fingerprint = self._fingerprint(
            active_bindings,
            active_segments,
            has_active_lease,
            effective_deadline,
        )
        version = self._next_version(cache_block_key, fingerprint)
        retention_class = strongest_retention_class(active_segments)
        effective_tier = highest_current_workflow_tier(active_segments)
        known_lower_bounds = [
            segment.next_use_lower_bound
            for segment in active_segments
            if segment.next_use_lower_bound is not None
        ]
        known_estimates = [
            segment.next_use_estimate
            for segment in active_segments
            if segment.next_use_estimate is not None
        ]
        has_unknown_next_use = any(
            segment.has_unknown_next_use for segment in active_segments
        )
        confidence = 0.0
        if active_segments:
            confidence = min(segment.next_use_confidence for segment in active_segments)
        return BlockPolicy(
            cache_block_key=cache_block_key,
            block_policy_version=version,
            policy_fingerprint=fingerprint,
            active_binding_count=len(active_bindings),
            active_owner_count=len({binding.request_id for binding in active_bindings}),
            required_now=required_now,
            effective_tier=effective_tier,
            retention_class=retention_class,
            has_active_lease=has_active_lease,
            effective_deadline_mono=effective_deadline,
            next_use_lower_bound=min(known_lower_bounds) if known_lower_bounds else None,
            next_use_estimate=min(known_estimates) if known_estimates else None,
            has_unknown_next_use=has_unknown_next_use,
            aggregated_next_use_confidence=confidence,
            offload_eligibility=self._offload_eligibility(
                required_now,
                has_active_lease,
                effective_tier,
                retention_class,
            ),
            restore_priority=RestorePriority.REQUIRED_NOW
            if required_now
            else RestorePriority.PREFETCH
            if known_lower_bounds
            else RestorePriority.NONE,
            reclaim_class=self._reclaim_class(retention_class, active_bindings),
        )

    def _next_version(self, cache_block_key: CacheBlockKey, fingerprint: str) -> int:
        previous = self._fingerprints.get(cache_block_key)
        if previous == fingerprint:
            return self._versions[cache_block_key]
        next_version = self._versions.get(cache_block_key, 0) + 1
        self._fingerprints[cache_block_key] = fingerprint
        self._versions[cache_block_key] = next_version
        return next_version

    @staticmethod
    def _fingerprint(
        bindings: list[SegmentBinding],
        segments: list[SegmentMeta],
        has_active_lease: bool,
        effective_deadline: float | None,
    ) -> str:
        binding_part = tuple(
            sorted((binding.binding_id, binding.state.value, binding.request_id) for binding in bindings)
        )
        segment_part = tuple(
            sorted(
                (
                    segment.segment_id,
                    segment.policy_input_version,
                    segment.task_tier.value,
                    segment.retention_class.value,
                    segment.next_use_lower_bound,
                    segment.next_use_estimate,
                    segment.has_unknown_next_use,
                    segment.next_use_confidence,
                )
                for segment in segments
            )
        )
        return repr((binding_part, segment_part, has_active_lease, effective_deadline))

    @staticmethod
    def _offload_eligibility(
        required_now: bool,
        has_active_lease: bool,
        effective_tier: TaskTier,
        retention_class: RetentionClass,
    ) -> OffloadEligibility:
        if required_now or has_active_lease:
            return OffloadEligibility.NOT_ELIGIBLE
        if retention_class in {RetentionClass.SEMANTIC_DEAD, RetentionClass.CACHE_EVICTABLE}:
            return OffloadEligibility.ELIGIBLE_HIGH
        if effective_tier == TaskTier.L2:
            return OffloadEligibility.ELIGIBLE_HIGH
        if effective_tier == TaskTier.L1:
            return OffloadEligibility.ELIGIBLE_LOW
        return OffloadEligibility.NOT_ELIGIBLE

    @staticmethod
    def _reclaim_class(
        retention_class: RetentionClass,
        active_bindings: list[SegmentBinding],
    ) -> ReclaimClass:
        if active_bindings:
            return ReclaimClass.NONE
        if retention_class == RetentionClass.SEMANTIC_DEAD:
            return ReclaimClass.SEMANTIC_DEAD
        if retention_class == RetentionClass.CACHE_EVICTABLE:
            return ReclaimClass.CACHE_EVICTABLE
        return ReclaimClass.NONE
