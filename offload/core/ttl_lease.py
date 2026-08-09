"""v3.4 TTL leases bound to SegmentBinding and CacheBlockKey."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from offload.core.identity import CacheBlockKey


class LeaseReason(str, Enum):
    TOOL_WAIT = "TOOL_WAIT"
    SUCCESSOR_PENDING = "SUCCESSOR_PENDING"
    MANUAL_PROTECT = "MANUAL_PROTECT"


@dataclass
class TTLLease:
    lease_id: str
    owner_request_id: str
    binding_id: str
    covered_cache_block_keys: list[CacheBlockKey]
    workflow_id: str
    workflow_epoch: int
    turn_id: int
    start_time_mono: float
    deadline_mono: float
    reason: LeaseReason
    valid: bool = True
    invalidated_at_mono: float | None = None

    def __post_init__(self) -> None:
        if not self.covered_cache_block_keys:
            raise ValueError("TTLLease must cover at least one CacheBlockKey")
        if self.deadline_mono < self.start_time_mono:
            raise ValueError("deadline_mono must not be earlier than start_time_mono")

    def covers(self, cache_block_key: CacheBlockKey) -> bool:
        return cache_block_key in self.covered_cache_block_keys

    def invalidate(self, invalidated_at_mono: float) -> None:
        if not self.valid:
            return
        self.valid = False
        self.invalidated_at_mono = invalidated_at_mono


class TTLLeaseTable:
    """Small in-memory lease index used by the v3.4 resolver tests."""

    def __init__(self) -> None:
        self._leases: dict[str, TTLLease] = {}

    def add(self, lease: TTLLease) -> None:
        if lease.lease_id in self._leases:
            raise RuntimeError(f"duplicate lease_id: {lease.lease_id}")
        self._leases[lease.lease_id] = lease

    def leases(self) -> list[TTLLease]:
        return list(self._leases.values())

    def get(self, lease_id: str) -> TTLLease:
        return self._leases[lease_id]

    def close_owner_request(
        self, owner_request_id: str, now_mono: float
    ) -> list[TTLLease]:
        closed = []
        for lease in self._leases.values():
            if lease.owner_request_id == owner_request_id and lease.valid:
                lease.invalidate(now_mono)
                closed.append(lease)
        return closed

    def close_binding(self, binding_id: str, now_mono: float) -> list[TTLLease]:
        closed = []
        for lease in self._leases.values():
            if lease.binding_id == binding_id and lease.valid:
                lease.invalidate(now_mono)
                closed.append(lease)
        return closed

    def expire(self, now_mono: float) -> list[TTLLease]:
        expired = []
        for lease in self._leases.values():
            if lease.valid and lease.deadline_mono <= now_mono:
                lease.invalidate(now_mono)
                expired.append(lease)
        return expired

    def valid_leases_for_block(self, cache_block_key: CacheBlockKey) -> list[TTLLease]:
        return [
            lease
            for lease in self._leases.values()
            if lease.valid and lease.covers(cache_block_key)
        ]

    def has_active_lease(self, cache_block_key: CacheBlockKey) -> bool:
        return bool(self.valid_leases_for_block(cache_block_key))

    def effective_deadline(self, cache_block_key: CacheBlockKey) -> float | None:
        leases = self.valid_leases_for_block(cache_block_key)
        if not leases:
            return None
        return max(lease.deadline_mono for lease in leases)
