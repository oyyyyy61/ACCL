"""Transfer handles for async KV cache migration paths."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from offload.runtime.cpu_block_buffer import CPUBlockBuffer
from offload.runtime.gpu_allocator import GPUBlockPayloadStore


class TransferDirection(str, Enum):
    D2H = "d2h"
    H2D = "h2d"


@dataclass(frozen=True)
class TransferHandle:
    transfer_id: int
    direction: TransferDirection
    request_id: str
    logical_block_ids: list[int]
    source_block_ids: list[int]
    target_block_ids: list[int]


class TransferEngine(Protocol):
    def bind_stores(
        self,
        cpu_buffer: CPUBlockBuffer,
        gpu_store: GPUBlockPayloadStore,
    ) -> None:
        """Attach block storage used by transfer completion."""

    def submit(
        self,
        direction: TransferDirection,
        request_id: str,
        logical_block_ids: list[int],
        source_block_ids: list[int],
        target_block_ids: list[int],
    ) -> TransferHandle:
        """Queue a transfer."""

    def complete(self, handle: TransferHandle) -> None:
        """Complete a queued transfer."""


class ManualTransferEngine:
    """Records copy requests and copies payloads when tests complete them."""

    def __init__(self) -> None:
        self._next_transfer_id = 0
        self.submitted: list[TransferHandle] = []
        self.completed: list[int] = []
        self._cpu_buffer: CPUBlockBuffer | None = None
        self._gpu_store: GPUBlockPayloadStore | None = None

    def bind_stores(
        self,
        cpu_buffer: CPUBlockBuffer,
        gpu_store: GPUBlockPayloadStore,
    ) -> None:
        self._cpu_buffer = cpu_buffer
        self._gpu_store = gpu_store

    def submit(
        self,
        direction: TransferDirection,
        request_id: str,
        logical_block_ids: list[int],
        source_block_ids: list[int],
        target_block_ids: list[int],
    ) -> TransferHandle:
        if len(logical_block_ids) != len(source_block_ids):
            raise ValueError("logical and source block counts differ")
        if len(source_block_ids) != len(target_block_ids):
            raise ValueError("source and target block counts differ")

        handle = TransferHandle(
            transfer_id=self._next_transfer_id,
            direction=direction,
            request_id=request_id,
            logical_block_ids=list(logical_block_ids),
            source_block_ids=list(source_block_ids),
            target_block_ids=list(target_block_ids),
        )
        self._next_transfer_id += 1
        self.submitted.append(handle)
        return handle

    def complete(self, handle: TransferHandle) -> None:
        self._copy_payloads(handle)
        self.completed.append(handle.transfer_id)

    def _copy_payloads(self, handle: TransferHandle) -> None:
        if self._cpu_buffer is None or self._gpu_store is None:
            return

        if handle.direction == TransferDirection.D2H:
            for gpu_block_id, cpu_block_id in zip(
                handle.source_block_ids,
                handle.target_block_ids,
                strict=True,
            ):
                payload = self._gpu_store.read_block(gpu_block_id)
                cpu_block = self._cpu_buffer.get(cpu_block_id)
                if len(payload) != cpu_block.block_size_bytes:
                    raise ValueError(
                        f"GPU block {gpu_block_id} has {len(payload)} bytes, "
                        f"expected {cpu_block.block_size_bytes}"
                    )
                cpu_block.payload[:] = payload
            return

        for cpu_block_id, gpu_block_id in zip(
            handle.source_block_ids,
            handle.target_block_ids,
            strict=True,
        ):
            cpu_block = self._cpu_buffer.get(cpu_block_id)
            self._gpu_store.write_block(gpu_block_id, cpu_block.payload)
