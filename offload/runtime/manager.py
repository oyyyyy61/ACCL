"""Correctness-first Agent-aware KV offload manager v0."""

from dataclasses import dataclass

from offload.runtime.cpu_block_buffer import CPUBlockBuffer
from offload.runtime.gpu_allocator import GPUBlockAllocator
from offload.runtime.location_table import KVLocationTable
from offload.core.policy import LayeredOffloadSelector, OffloadPolicyConfig, SegmentDecision
from offload.runtime.transfer import ManualTransferEngine, TransferDirection, TransferHandle
from offload.core.types import KVBlockEntry, KVLocation, RequestState, SegmentType


@dataclass
class RequestRecord:
    request_id: str
    agent_id: str
    state: RequestState = RequestState.RUNNING_GPU
    tool_finished: bool = False
    predicted_tool_ms: float | None = None


class AgentKVOffloadManager:
    """Runs the v0 call_start/call_finish KV migration state machine."""

    def __init__(
        self,
        cpu_buffer: CPUBlockBuffer,
        gpu_allocator: GPUBlockAllocator,
        location_table: KVLocationTable | None = None,
        transfer_engine: ManualTransferEngine | None = None,
        offload_policy: OffloadPolicyConfig | None = None,
    ) -> None:
        self.cpu_buffer = cpu_buffer
        self.gpu_allocator = gpu_allocator
        self.location_table = location_table or KVLocationTable()
        self.transfer_engine = transfer_engine or ManualTransferEngine()
        self.offload_policy = offload_policy or OffloadPolicyConfig()
        self.offload_selector = LayeredOffloadSelector(self.offload_policy)
        self._requests: dict[str, RequestRecord] = {}
        self._pending_transfers: dict[int, TransferHandle] = {}
        self._bind_transfer_stores_if_available()

    def register_request(
        self,
        request_id: str,
        agent_id: str,
        gpu_block_ids: list[int],
        segment_types: list[SegmentType] | None = None,
        ref_counts: list[int] | None = None,
    ) -> None:
        if request_id in self._requests:
            raise RuntimeError(f"request already registered: {request_id}")
        self.location_table.register_gpu_blocks(
            request_id=request_id,
            agent_id=agent_id,
            gpu_block_ids=gpu_block_ids,
            segment_types=segment_types,
            ref_counts=ref_counts,
        )
        self._requests[request_id] = RequestRecord(
            request_id=request_id,
            agent_id=agent_id,
        )

    def call_start(
        self,
        request_id: str,
        predicted_tool_ms: float | None = None,
        gpu_pressure: float | None = None,
        logical_block_ids: list[int] | None = None,
    ) -> TransferHandle | None:
        record = self._record(request_id)
        if record.state != RequestState.RUNNING_GPU:
            raise RuntimeError(
                f"call_start requires {RequestState.RUNNING_GPU}, got "
                f"{record.state}"
            )
        record.state = RequestState.WAITING_TOOL_GPU_RESIDENT
        record.tool_finished = False
        record.predicted_tool_ms = predicted_tool_ms
        if self.should_offload(
            request_id,
            predicted_tool_ms,
            gpu_pressure,
            logical_block_ids,
        ):
            candidate_ids = self.offload_candidate_logical_ids(
                request_id,
                logical_block_ids,
                predicted_tool_ms,
                gpu_pressure,
            )
            return self.try_offload(request_id, candidate_ids)
        return None

    def should_offload(
        self,
        request_id: str,
        predicted_tool_ms: float | None = None,
        gpu_pressure: float | None = None,
        logical_block_ids: list[int] | None = None,
    ) -> bool:
        return bool(
            self.offload_candidate_logical_ids(
                request_id,
                logical_block_ids,
                predicted_tool_ms,
                gpu_pressure,
            )
        )

    def offload_candidate_logical_ids(
        self,
        request_id: str,
        logical_block_ids: list[int] | None = None,
        predicted_tool_ms: float | None = None,
        gpu_pressure: float | None = None,
    ) -> list[int]:
        entries = self._gpu_entries_for_policy(
            request_id,
            logical_block_ids,
        )
        return self.offload_selector.select_offload_ids(
            entries,
            predicted_tool_ms=predicted_tool_ms,
            gpu_pressure=gpu_pressure,
            max_blocks=self.cpu_buffer.free_count,
        )

    def segment_decisions(
        self,
        request_id: str,
        logical_block_ids: list[int] | None = None,
        predicted_tool_ms: float | None = None,
        gpu_pressure: float | None = None,
    ) -> list[SegmentDecision]:
        entries = self._gpu_entries_for_policy(
            request_id,
            logical_block_ids,
        )
        return self.offload_selector.decide(
            entries,
            predicted_tool_ms=predicted_tool_ms,
            gpu_pressure=gpu_pressure,
        )

    def try_offload(
        self,
        request_id: str,
        logical_block_ids: list[int] | None = None,
    ) -> TransferHandle:
        record = self._record(request_id)
        if record.state != RequestState.WAITING_TOOL_GPU_RESIDENT:
            raise RuntimeError(
                f"offload requires waiting GPU-resident state, got "
                f"{record.state}"
            )

        entries = self.location_table.select_gpu_resident_blocks(
            request_id,
            logical_block_ids,
        )
        if not entries:
            raise RuntimeError(f"request {request_id} has no offloadable blocks")

        logical_ids = [entry.logical_block_id for entry in entries]
        gpu_ids = [self._require_gpu_block(entry) for entry in entries]
        cpu_ids = self.cpu_buffer.allocate(
            count=len(entries),
            request_id=request_id,
            logical_block_ids=logical_ids,
        )

        self.cpu_buffer.mark_d2h_copying(cpu_ids)
        self.location_table.mark_d2h_copying(
            request_id,
            list(zip(logical_ids, cpu_ids, strict=True)),
        )
        record.state = RequestState.OFFLOADING_TO_CPU

        handle = self.transfer_engine.submit(
            direction=TransferDirection.D2H,
            request_id=request_id,
            logical_block_ids=logical_ids,
            source_block_ids=gpu_ids,
            target_block_ids=cpu_ids,
        )
        self._pending_transfers[handle.transfer_id] = handle
        return handle

    def call_finish(self, request_id: str) -> TransferHandle | None:
        record = self._record(request_id)
        record.tool_finished = True
        if record.state == RequestState.WAITING_TOOL_GPU_RESIDENT:
            record.state = RequestState.GPU_READY
            return None
        if record.state == RequestState.WAITING_TOOL_CPU_RESIDENT:
            return self.start_reload(request_id)
        if record.state == RequestState.GPU_READY:
            return None
        if record.state == RequestState.OFFLOADING_TO_CPU:
            return None
        if record.state == RequestState.UPLOADING_TO_GPU:
            return None
        raise RuntimeError(f"call_finish cannot run from state {record.state}")

    def start_reload(self, request_id: str) -> TransferHandle:
        record = self._record(request_id)
        if record.state != RequestState.WAITING_TOOL_CPU_RESIDENT:
            raise RuntimeError(
                f"reload requires CPU-resident waiting state, got "
                f"{record.state}"
            )

        cpu_entries = [
            entry
            for entry in self.location_table.entries_for_request(request_id)
            if entry.location == KVLocation.CPU
        ]
        if not cpu_entries:
            record.state = RequestState.GPU_READY
            raise RuntimeError(f"request {request_id} has no CPU-resident blocks")

        logical_ids = [entry.logical_block_id for entry in cpu_entries]
        cpu_ids = [self._require_cpu_block(entry) for entry in cpu_entries]
        gpu_ids = self.gpu_allocator.allocate(len(cpu_entries))

        self.cpu_buffer.mark_h2d_copying(cpu_ids)
        self.location_table.mark_h2d_copying(
            request_id,
            list(zip(logical_ids, gpu_ids, strict=True)),
        )
        record.state = RequestState.UPLOADING_TO_GPU

        handle = self.transfer_engine.submit(
            direction=TransferDirection.H2D,
            request_id=request_id,
            logical_block_ids=logical_ids,
            source_block_ids=cpu_ids,
            target_block_ids=gpu_ids,
        )
        self._pending_transfers[handle.transfer_id] = handle
        return handle

    def complete_transfer(self, transfer_id: int) -> TransferHandle | None:
        handle = self._pending_transfers.pop(transfer_id)
        record = self._record(handle.request_id)
        self.transfer_engine.complete(handle)

        if handle.direction == TransferDirection.D2H:
            if record.state != RequestState.OFFLOADING_TO_CPU:
                raise RuntimeError(
                    f"D2H completion saw invalid state {record.state}"
                )
            self.location_table.mark_cpu_resident(
                handle.request_id,
                handle.logical_block_ids,
            )
            self.cpu_buffer.mark_cpu_resident(handle.target_block_ids)
            self.gpu_allocator.free(handle.source_block_ids)
            record.state = RequestState.WAITING_TOOL_CPU_RESIDENT
            if record.tool_finished:
                return self.start_reload(handle.request_id)
            return None

        if record.state != RequestState.UPLOADING_TO_GPU:
            raise RuntimeError(f"H2D completion saw invalid state {record.state}")
        self.location_table.mark_gpu_resident(
            handle.request_id,
            handle.logical_block_ids,
        )
        self.cpu_buffer.release(handle.source_block_ids)
        record.state = RequestState.GPU_READY
        return None

    def admit_ready(self, request_id: str) -> list[int]:
        record = self._record(request_id)
        if record.state != RequestState.GPU_READY:
            raise RuntimeError(
                f"request {request_id} is {record.state}; not GPU ready"
            )
        block_table = self.location_table.gpu_block_table(request_id)
        record.state = RequestState.RUNNING_GPU
        record.tool_finished = False
        return block_table

    def request_state(self, request_id: str) -> RequestState:
        return self._record(request_id).state

    def _gpu_entries_for_policy(
        self,
        request_id: str,
        logical_block_ids: list[int] | None = None,
    ) -> list[KVBlockEntry]:
        if logical_block_ids is None:
            entries = self.location_table.entries_for_request(request_id)
        else:
            entries = [self.location_table.get(request_id, block_id) for block_id in logical_block_ids]
        for entry in entries:
            if entry.location != KVLocation.GPU:
                raise RuntimeError(
                    f"logical block {entry.logical_block_id} is "
                    f"{entry.location}; expected {KVLocation.GPU}"
                )
        return entries

    def _record(self, request_id: str) -> RequestRecord:
        try:
            return self._requests[request_id]
        except KeyError as exc:
            raise KeyError(f"unknown request {request_id}") from exc

    def _bind_transfer_stores_if_available(self) -> None:
        gpu_block_size = getattr(self.gpu_allocator, "block_size_bytes", None)
        if gpu_block_size != self.cpu_buffer.block_size_bytes:
            return
        bind_stores = getattr(self.transfer_engine, "bind_stores", None)
        if bind_stores is None:
            return
        bind_stores(self.cpu_buffer, self.gpu_allocator)

    @staticmethod
    def _require_gpu_block(entry: KVBlockEntry) -> int:
        gpu_block_id = entry.gpu_block_id
        if gpu_block_id is None:
            raise RuntimeError("entry has no GPU block")
        return gpu_block_id

    @staticmethod
    def _require_cpu_block(entry: KVBlockEntry) -> int:
        cpu_block_id = entry.cpu_block_id
        if cpu_block_id is None:
            raise RuntimeError("entry has no CPU block")
        return cpu_block_id
