"""Shared data types for the Agent-aware KV offload prototype."""

from dataclasses import dataclass
from enum import Enum


class RequestState(str, Enum):
    RUNNING_GPU = "running_gpu"
    WAITING_TOOL_GPU_RESIDENT = "waiting_tool_gpu_resident"
    OFFLOADING_TO_CPU = "offloading_to_cpu"
    WAITING_TOOL_CPU_RESIDENT = "waiting_tool_cpu_resident"
    UPLOADING_TO_GPU = "uploading_to_gpu"
    GPU_READY = "gpu_ready"


class KVLocation(str, Enum):
    GPU = "gpu"
    CPU = "cpu"
    D2H_COPYING = "d2h_copying"
    H2D_COPYING = "h2d_copying"


class SegmentType(str, Enum):
    L0 = "l0"
    L1 = "l1"
    L2_RESUME = "l2_resume"
    L2_HISTORY = "l2_history"
    L2_DEAD = "l2_dead"


@dataclass(frozen=True)
class LogicalBlockKey:
    request_id: str
    logical_block_id: int


@dataclass
class KVBlockEntry:
    request_id: str
    agent_id: str
    logical_block_id: int
    location: KVLocation
    gpu_block_id: int | None
    cpu_block_id: int | None
    segment_type: SegmentType
    ref_count: int
    version: int = 0
