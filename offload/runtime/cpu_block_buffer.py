"""CPU-side block pool for v0 KV cache offload."""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class CPUBlockState(str, Enum):
    FREE = "free"
    RESERVED = "reserved"
    D2H_COPYING = "d2h_copying"
    CPU_RESIDENT = "cpu_resident"
    H2D_COPYING = "h2d_copying"


@dataclass
class CPUBlock:
    block_id: int
    block_size_bytes: int
    state: CPUBlockState = CPUBlockState.FREE
    request_id: str | None = None
    logical_block_id: int | None = None
    payload: bytearray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.payload = bytearray(self.block_size_bytes)


class CPUBlockBuffer:
    """Fixed-size CPU KV block pool with explicit copy states."""

    def __init__(self, num_blocks: int, block_size_bytes: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size_bytes <= 0:
            raise ValueError("block_size_bytes must be positive")

        self.block_size_bytes = block_size_bytes
        self._blocks = [
            CPUBlock(block_id=i, block_size_bytes=block_size_bytes)
            for i in range(num_blocks)
        ]
        self._free_block_ids: deque[int] = deque(range(num_blocks))

    @property
    def capacity(self) -> int:
        return len(self._blocks)

    @property
    def free_count(self) -> int:
        return len(self._free_block_ids)

    def get(self, block_id: int) -> CPUBlock:
        try:
            return self._blocks[block_id]
        except IndexError as exc:
            raise KeyError(f"unknown CPU block {block_id}") from exc

    def allocate(
        self,
        count: int,
        request_id: str,
        logical_block_ids: list[int],
    ) -> list[int]:
        if count != len(logical_block_ids):
            raise ValueError("count must match logical_block_ids length")
        if count > self.free_count:
            raise RuntimeError(
                f"CPU block buffer has {self.free_count} free blocks, "
                f"but {count} are required"
            )

        allocated = [self._free_block_ids.popleft() for _ in range(count)]
        for cpu_block_id, logical_block_id in zip(
            allocated, logical_block_ids, strict=True
        ):
            block = self.get(cpu_block_id)
            block.state = CPUBlockState.RESERVED
            block.request_id = request_id
            block.logical_block_id = logical_block_id
        return allocated

    def mark_d2h_copying(self, block_ids: list[int]) -> None:
        self._transition_many(
            block_ids,
            expected=CPUBlockState.RESERVED,
            target=CPUBlockState.D2H_COPYING,
        )

    def mark_cpu_resident(self, block_ids: list[int]) -> None:
        self._transition_many(
            block_ids,
            expected=CPUBlockState.D2H_COPYING,
            target=CPUBlockState.CPU_RESIDENT,
        )

    def mark_h2d_copying(self, block_ids: list[int]) -> None:
        self._transition_many(
            block_ids,
            expected=CPUBlockState.CPU_RESIDENT,
            target=CPUBlockState.H2D_COPYING,
        )

    def release(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            block = self.get(block_id)
            if block.state != CPUBlockState.H2D_COPYING:
                raise RuntimeError(
                    f"CPU block {block_id} is {block.state}; expected "
                    f"{CPUBlockState.H2D_COPYING}"
                )
            block.payload[:] = b"\x00" * block.block_size_bytes
            block.state = CPUBlockState.FREE
            block.request_id = None
            block.logical_block_id = None
            self._free_block_ids.append(block_id)

    def release_reserved(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            block = self.get(block_id)
            if block.state != CPUBlockState.RESERVED:
                raise RuntimeError(
                    f"CPU block {block_id} is {block.state}; expected "
                    f"{CPUBlockState.RESERVED}"
                )
            block.state = CPUBlockState.FREE
            block.request_id = None
            block.logical_block_id = None
            self._free_block_ids.appendleft(block_id)

    def _transition_many(
        self,
        block_ids: list[int],
        expected: CPUBlockState,
        target: CPUBlockState,
    ) -> None:
        for block_id in block_ids:
            block = self.get(block_id)
            if block.state != expected:
                raise RuntimeError(
                    f"CPU block {block_id} is {block.state}; expected "
                    f"{expected}"
                )
        for block_id in block_ids:
            self.get(block_id).state = target
