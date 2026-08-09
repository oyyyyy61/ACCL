"""Small GPU block allocator interface used by the v0 offload manager."""

from collections import deque
from collections.abc import Iterable
from typing import Protocol


class GPUBlockAllocator(Protocol):
    def allocate(self, count: int) -> list[int]:
        """Reserve GPU physical blocks."""

    def free(self, block_ids: Iterable[int]) -> None:
        """Return GPU physical blocks to the free pool."""


class GPUBlockPayloadStore(Protocol):
    def read_block(self, block_id: int) -> bytes:
        """Read one physical GPU KV block as bytes."""

    def write_block(self, block_id: int, payload: bytes | bytearray) -> None:
        """Overwrite one physical GPU KV block."""


class InMemoryGPUBlockAllocator:
    """Test adapter that models vLLM GPU physical block allocation."""

    def __init__(
        self,
        num_blocks: int,
        initially_allocated: Iterable[int] = (),
        block_size_bytes: int | None = None,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size_bytes is not None and block_size_bytes <= 0:
            raise ValueError("block_size_bytes must be positive")

        allocated = set(initially_allocated)
        unknown = [block_id for block_id in allocated if block_id >= num_blocks]
        if unknown:
            raise ValueError(f"initially allocated blocks out of range: {unknown}")

        self.num_blocks = num_blocks
        self.block_size_bytes = block_size_bytes
        self.allocated = set(allocated)
        self._free_block_ids: deque[int] = deque(
            block_id for block_id in range(num_blocks) if block_id not in allocated
        )
        self._payloads: dict[int, bytearray] = {}
        if block_size_bytes is not None:
            self._payloads = {
                block_id: bytearray(block_size_bytes) for block_id in range(num_blocks)
            }

    @property
    def free_count(self) -> int:
        return len(self._free_block_ids)

    def allocate(self, count: int) -> list[int]:
        if count > self.free_count:
            raise RuntimeError(
                f"GPU allocator has {self.free_count} free blocks, "
                f"but {count} are required"
            )

        block_ids = [self._free_block_ids.popleft() for _ in range(count)]
        self.allocated.update(block_ids)
        return block_ids

    def free(self, block_ids: Iterable[int]) -> None:
        for block_id in block_ids:
            if block_id not in self.allocated:
                raise RuntimeError(f"GPU block {block_id} is not allocated")
        for block_id in block_ids:
            self.allocated.remove(block_id)
            self._free_block_ids.append(block_id)

    def seed_block(self, block_id: int, payload: bytes | bytearray) -> None:
        self.write_block(block_id, payload)

    def read_block(self, block_id: int) -> bytes:
        self._ensure_payloads_enabled()
        self._validate_block_id(block_id)
        return bytes(self._payloads[block_id])

    def write_block(self, block_id: int, payload: bytes | bytearray) -> None:
        self._ensure_payloads_enabled()
        self._validate_block_id(block_id)
        if len(payload) != self.block_size_bytes:
            raise ValueError(
                f"payload has {len(payload)} bytes, expected "
                f"{self.block_size_bytes}"
            )
        self._payloads[block_id][:] = payload

    def _ensure_payloads_enabled(self) -> None:
        if self.block_size_bytes is None:
            raise RuntimeError("GPU block payload store is not enabled")

    def _validate_block_id(self, block_id: int) -> None:
        if block_id < 0 or block_id >= self.num_blocks:
            raise KeyError(f"unknown GPU block {block_id}")
