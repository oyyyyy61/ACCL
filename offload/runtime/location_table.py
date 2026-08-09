"""Logical KV block placement table for Agent-aware offload v0."""

from collections.abc import Iterable

from offload.core.types import (
    KVBlockEntry,
    KVLocation,
    LogicalBlockKey,
    SegmentType,
)


class KVLocationTable:
    """Tracks logical KV blocks across GPU, CPU, and copy states."""

    def __init__(self) -> None:
        self._entries: dict[LogicalBlockKey, KVBlockEntry] = {}

    def register_gpu_blocks(
        self,
        request_id: str,
        agent_id: str,
        gpu_block_ids: list[int],
        segment_types: list[SegmentType] | None = None,
        ref_counts: list[int] | None = None,
    ) -> None:
        if segment_types is None:
            segment_types = [SegmentType.L2_RESUME] * len(gpu_block_ids)
        if ref_counts is None:
            ref_counts = [1] * len(gpu_block_ids)
        if len(segment_types) != len(gpu_block_ids):
            raise ValueError("segment_types length must match gpu_block_ids")
        if len(ref_counts) != len(gpu_block_ids):
            raise ValueError("ref_counts length must match gpu_block_ids")

        for logical_block_id, gpu_block_id in enumerate(gpu_block_ids):
            key = LogicalBlockKey(request_id, logical_block_id)
            if key in self._entries:
                raise RuntimeError(f"logical block already registered: {key}")
            self._entries[key] = KVBlockEntry(
                request_id=request_id,
                agent_id=agent_id,
                logical_block_id=logical_block_id,
                location=KVLocation.GPU,
                gpu_block_id=gpu_block_id,
                cpu_block_id=None,
                segment_type=segment_types[logical_block_id],
                ref_count=ref_counts[logical_block_id],
                version=0,
            )

    def entries_for_request(self, request_id: str) -> list[KVBlockEntry]:
        entries = [
            entry
            for key, entry in self._entries.items()
            if key.request_id == request_id
        ]
        entries.sort(key=lambda entry: entry.logical_block_id)
        return entries

    def get(self, request_id: str, logical_block_id: int) -> KVBlockEntry:
        key = LogicalBlockKey(request_id, logical_block_id)
        try:
            return self._entries[key]
        except KeyError as exc:
            raise KeyError(
                f"unknown logical block {request_id}:{logical_block_id}"
            ) from exc

    def select_gpu_resident_blocks(
        self,
        request_id: str,
        logical_block_ids: Iterable[int] | None = None,
    ) -> list[KVBlockEntry]:
        if logical_block_ids is None:
            entries = self.entries_for_request(request_id)
        else:
            entries = [self.get(request_id, block_id) for block_id in logical_block_ids]

        selected = []
        for entry in entries:
            if entry.location != KVLocation.GPU:
                raise RuntimeError(
                    f"logical block {entry.logical_block_id} is "
                    f"{entry.location}; expected {KVLocation.GPU}"
                )
            if entry.ref_count > 1:
                continue
            selected.append(entry)
        return selected

    def mark_d2h_copying(
        self,
        request_id: str,
        mappings: list[tuple[int, int]],
    ) -> None:
        for logical_block_id, cpu_block_id in mappings:
            entry = self.get(request_id, logical_block_id)
            if entry.location != KVLocation.GPU or entry.gpu_block_id is None:
                raise RuntimeError(
                    f"logical block {logical_block_id} is not GPU resident"
                )
            entry.location = KVLocation.D2H_COPYING
            entry.cpu_block_id = cpu_block_id
            entry.version += 1

    def mark_cpu_resident(self, request_id: str, logical_block_ids: list[int]) -> None:
        for logical_block_id in logical_block_ids:
            entry = self.get(request_id, logical_block_id)
            if (
                entry.location != KVLocation.D2H_COPYING
                or entry.cpu_block_id is None
                or entry.gpu_block_id is None
            ):
                raise RuntimeError(
                    f"logical block {logical_block_id} is not D2H copying"
                )
            entry.location = KVLocation.CPU
            entry.gpu_block_id = None
            entry.version += 1

    def mark_h2d_copying(
        self,
        request_id: str,
        mappings: list[tuple[int, int]],
    ) -> None:
        for logical_block_id, gpu_block_id in mappings:
            entry = self.get(request_id, logical_block_id)
            if entry.location != KVLocation.CPU or entry.cpu_block_id is None:
                raise RuntimeError(
                    f"logical block {logical_block_id} is not CPU resident"
                )
            entry.location = KVLocation.H2D_COPYING
            entry.gpu_block_id = gpu_block_id
            entry.version += 1

    def mark_gpu_resident(self, request_id: str, logical_block_ids: list[int]) -> None:
        for logical_block_id in logical_block_ids:
            entry = self.get(request_id, logical_block_id)
            if (
                entry.location != KVLocation.H2D_COPYING
                or entry.gpu_block_id is None
                or entry.cpu_block_id is None
            ):
                raise RuntimeError(
                    f"logical block {logical_block_id} is not H2D copying"
                )
            entry.location = KVLocation.GPU
            entry.cpu_block_id = None
            entry.version += 1

    def gpu_block_table(self, request_id: str) -> list[int]:
        block_table = []
        for entry in self.entries_for_request(request_id):
            if entry.location != KVLocation.GPU or entry.gpu_block_id is None:
                raise RuntimeError(
                    f"logical block {entry.logical_block_id} is "
                    f"{entry.location}; GPU block table is not ready"
                )
            block_table.append(entry.gpu_block_id)
        return block_table
