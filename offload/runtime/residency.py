"""v3.4 canonical block residency state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from offload.core.identity import CacheBlockKey, ReplicaHandle


class ResidencyState(str, Enum):
    GPU_ONLY = "GPU_ONLY"
    CPU_ONLY = "CPU_ONLY"
    GPU_AND_CPU = "GPU_AND_CPU"
    D2H_COPYING = "D2H_COPYING"
    H2D_COPYING = "H2D_COPYING"
    FREED = "FREED"


@dataclass
class BlockResidencyRecord:
    cache_block_key: CacheBlockKey
    state: ResidencyState
    gpu_replica: ReplicaHandle | None = None
    cpu_replica: ReplicaHandle | None = None
    gpu_copy_valid: bool = False
    cpu_copy_valid: bool = False
    execution_mapping_ready: bool = False
    content_version: int = 0
    location_version: int = 0
    last_write_event: object | None = None
    sealed: bool = True
    inflight_transfer_task_id: str | None = None

    def __post_init__(self) -> None:
        if self.content_version < 0:
            raise ValueError("content_version must be non-negative")
        if self.location_version < 0:
            raise ValueError("location_version must be non-negative")
