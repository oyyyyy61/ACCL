"""Adapter boundary for wiring the V0 manager into vLLM scheduling."""

from dataclasses import dataclass

from offload.runtime.manager import AgentKVOffloadManager
from offload.runtime.transfer import TransferHandle
from offload.core.types import RequestState, SegmentType


@dataclass(frozen=True)
class SchedulerAdmission:
    request_id: str
    ready: bool
    block_table: list[int] | None
    reason: str


class VLLMOffloadAdapter:
    """Small facade that exposes vLLM-facing event and scheduling hooks."""

    def __init__(self, manager: AgentKVOffloadManager) -> None:
        self.manager = manager

    def register_request_from_block_table(
        self,
        request_id: str,
        agent_id: str,
        block_table: list[int],
        segment_types: list[SegmentType] | None = None,
        ref_counts: list[int] | None = None,
    ) -> None:
        self.manager.register_request(
            request_id=request_id,
            agent_id=agent_id,
            gpu_block_ids=block_table,
            segment_types=segment_types,
            ref_counts=ref_counts,
        )

    def on_call_start(
        self,
        request_id: str,
        predicted_tool_ms: float | None = None,
        gpu_pressure: float | None = None,
    ) -> TransferHandle | None:
        return self.manager.call_start(
            request_id=request_id,
            predicted_tool_ms=predicted_tool_ms,
            gpu_pressure=gpu_pressure,
        )

    def on_call_finish(self, request_id: str) -> TransferHandle | None:
        return self.manager.call_finish(request_id)

    def on_transfer_complete(self, transfer_id: int) -> TransferHandle | None:
        return self.manager.complete_transfer(transfer_id)

    def scheduler_admission(self, request_id: str) -> SchedulerAdmission:
        state = self.manager.request_state(request_id)
        if state == RequestState.RUNNING_GPU:
            return SchedulerAdmission(
                request_id=request_id,
                ready=True,
                block_table=self.manager.location_table.gpu_block_table(request_id),
                reason="running on GPU",
            )
        if state == RequestState.GPU_READY:
            return SchedulerAdmission(
                request_id=request_id,
                ready=True,
                block_table=self.manager.location_table.gpu_block_table(request_id),
                reason="reload complete",
            )
        return SchedulerAdmission(
            request_id=request_id,
            ready=False,
            block_table=None,
            reason=f"request is {state}",
        )

    def admit_request(self, request_id: str) -> list[int]:
        admission = self.scheduler_admission(request_id)
        if not admission.ready or admission.block_table is None:
            raise RuntimeError(
                f"request {request_id} cannot be admitted: {admission.reason}"
            )
        if self.manager.request_state(request_id) == RequestState.GPU_READY:
            return self.manager.admit_ready(request_id)
        return admission.block_table
