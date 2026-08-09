"""v3.4 transfer task state for full-block D2H/H2D copies."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from offload.core.identity import CacheBlockKey, ExecutionBlockRef, ReplicaHandle


class TransferDirection(str, Enum):
    D2H = "D2H"
    H2D = "H2D"


class TransferStatus(str, Enum):
    CREATED = "CREATED"
    RESERVED = "RESERVED"
    COPYING = "COPYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    POLICY_STALE = "POLICY_STALE"
    DATA_STALE = "DATA_STALE"
    ALLOCATION_STALE = "ALLOCATION_STALE"


@dataclass
class TransferTask:
    task_id: str
    intent_id: str
    attempt: int
    cache_block_key: CacheBlockKey
    direction: TransferDirection
    source_replica: ReplicaHandle
    target_replica: ReplicaHandle
    expected_location_version: int
    expected_content_version: int
    expected_block_policy_version: int
    created_at_mono: float
    expires_at_mono: float
    copy_event: object | None = None
    execution_block_refs: tuple[ExecutionBlockRef, ...] = field(default_factory=tuple)
    status: TransferStatus = TransferStatus.CREATED
    checksum_before: str | None = None
    checksum_after: str | None = None

    def __post_init__(self) -> None:
        if self.attempt < 1:
            raise ValueError("attempt must start at 1")
        if self.expires_at_mono < self.created_at_mono:
            raise ValueError("expires_at_mono must not be earlier than created_at_mono")

    def mark_reserved(self) -> None:
        self.status = TransferStatus.RESERVED

    def mark_copying(self) -> None:
        self.status = TransferStatus.COPYING

    def mark_completed(self, checksum_after: str) -> None:
        self.status = TransferStatus.COMPLETED
        self.checksum_after = checksum_after
