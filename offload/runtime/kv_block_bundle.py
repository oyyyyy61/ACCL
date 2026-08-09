"""v3.4 KV block bundle metadata and checksum helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from offload.core.identity import CacheBlockKey, KVLayoutDescriptor, ReplicaHandle


@dataclass(frozen=True)
class TensorRegion:
    layer_index: int
    tensor_name: str
    offset_bytes: int
    length_bytes: int

    def __post_init__(self) -> None:
        if self.layer_index < 0:
            raise ValueError("layer_index must be non-negative")
        if self.offset_bytes < 0 or self.length_bytes <= 0:
            raise ValueError("tensor region offset must be non-negative and length positive")
        if self.tensor_name not in {"K", "V"}:
            raise ValueError("tensor_name must be K or V")


@dataclass
class KVBlockBundle:
    cache_block_key: CacheBlockKey
    layout: KVLayoutDescriptor
    valid_token_count: int
    sealed: bool
    content_version: int
    gpu_replica: ReplicaHandle | None = None
    cpu_replica: ReplicaHandle | None = None
    k_tensor_regions_by_layer: list[TensorRegion] | None = None
    v_tensor_regions_by_layer: list[TensorRegion] | None = None
    total_bytes: int = 0
    payload: bytes = b""

    def __post_init__(self) -> None:
        if self.valid_token_count < 0:
            raise ValueError("valid_token_count must be non-negative")
        if self.valid_token_count > self.layout.block_size:
            raise ValueError("valid_token_count cannot exceed layout.block_size")
        if self.content_version < 0:
            raise ValueError("content_version must be non-negative")
        if self.total_bytes == 0 and self.payload:
            self.total_bytes = len(self.payload)
        if self.total_bytes < 0:
            raise ValueError("total_bytes must be non-negative")
        if self.payload and self.total_bytes != len(self.payload):
            raise ValueError("payload length must match total_bytes")
        self.validate_regions()

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()

    @property
    def has_complete_layer_regions(self) -> bool:
        try:
            self.validate_regions(require_complete=True)
        except ValueError:
            return False
        return True

    def require_transferable(self) -> None:
        if not self.sealed:
            raise RuntimeError("only sealed KVBlockBundle can be transferred")
        if not self.has_complete_layer_regions:
            raise RuntimeError("KVBlockBundle must include complete layer K/V regions")
        if not self.payload:
            raise RuntimeError("KVBlockBundle requires payload bytes for transfer")

    def require_sealed(self) -> None:
        self.require_transferable()

    def validate_regions(self, *, require_complete: bool = False) -> None:
        k_regions = self.k_tensor_regions_by_layer or []
        v_regions = self.v_tensor_regions_by_layer or []
        if not k_regions and not v_regions and not require_complete:
            return
        expected = set(range(self.layout.num_layers))
        k_layers = {region.layer_index for region in k_regions}
        v_layers = {region.layer_index for region in v_regions}
        if any(region.tensor_name != "K" for region in k_regions):
            raise ValueError("all k_tensor_regions_by_layer entries must be K regions")
        if any(region.tensor_name != "V" for region in v_regions):
            raise ValueError("all v_tensor_regions_by_layer entries must be V regions")
        if any(layer not in expected for layer in k_layers | v_layers):
            raise ValueError("tensor region layer_index is outside layout.num_layers")
        if len(k_layers) != len(k_regions):
            raise ValueError("duplicate K tensor region layer")
        if len(v_layers) != len(v_regions):
            raise ValueError("duplicate V tensor region layer")
        if require_complete and (k_layers != expected or v_layers != expected):
            raise ValueError("KVBlockBundle must contain exactly one K and one V region per layer")
