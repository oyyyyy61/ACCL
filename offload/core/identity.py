"""v3.4 stable KV block identity primitives."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DeviceType(str, Enum):
    GPU = "GPU"
    CPU = "CPU"


@dataclass(frozen=True, order=True)
class CacheBlockKey:
    """Stable identity for KV content that may outlive one request."""

    block_hash: str
    parent_block_hash: str | None
    model_fingerprint: str
    tokenizer_fingerprint: str
    lora_or_adapter_fingerprint: str | None
    block_size: int
    kv_dtype: str
    prefix_cache_salt: str | None = None

    def __post_init__(self) -> None:
        if not self.block_hash:
            raise ValueError("block_hash is required")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if not self.model_fingerprint:
            raise ValueError("model_fingerprint is required")
        if not self.tokenizer_fingerprint:
            raise ValueError("tokenizer_fingerprint is required")
        if not self.kv_dtype:
            raise ValueError("kv_dtype is required")


@dataclass(frozen=True, order=True)
class ExecutionBlockRef:
    """Request-local vLLM logical block reference."""

    sequence_id: str
    logical_block_index: int
    request_id: str

    def __post_init__(self) -> None:
        if not self.sequence_id:
            raise ValueError("sequence_id is required")
        if self.logical_block_index < 0:
            raise ValueError("logical_block_index must be non-negative")
        if not self.request_id:
            raise ValueError("request_id is required")


@dataclass(frozen=True, order=True)
class ReplicaHandle:
    """Physical KV replica location with allocation generation."""

    device_type: DeviceType
    device_id: int | str
    physical_block_id: str
    allocation_generation: int

    def __post_init__(self) -> None:
        if not self.physical_block_id:
            raise ValueError("physical_block_id is required")
        if self.allocation_generation < 0:
            raise ValueError("allocation_generation must be non-negative")

    def same_allocation(self, other: "ReplicaHandle") -> bool:
        return self == other


@dataclass(frozen=True)
class KVLayoutDescriptor:
    """Frozen vLLM KV layout contract used by full-block copies."""

    target_vllm_commit: str
    model_id: str
    tokenizer_id: str
    attention_backend: str
    block_size: int
    kv_cache_dtype: str
    num_layers: int
    num_kv_heads: int
    head_size: int
    per_layer_shape: str
    per_layer_stride: str
    bytes_per_block: int

    def __post_init__(self) -> None:
        positive_fields = {
            "block_size": self.block_size,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_size": self.head_size,
            "bytes_per_block": self.bytes_per_block,
        }
        for name, value in positive_fields.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
