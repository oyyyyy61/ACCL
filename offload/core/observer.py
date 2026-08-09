"""Runtime DAG event observer for application-layer KV policy state."""

from __future__ import annotations

from dataclasses import dataclass, field

from offload.integrations.adapters import stable_content_hash
from offload.core.schema import ProgramState, ToolRecord, WorkflowPhase


@dataclass(frozen=True)
class DAGEvent:
    event_type: str
    program_id: str
    node_id: str | None = None
    timestamp_ms: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class DAGExecutionObserver:
    """Maintains ProgramState from workflow, node, branch, and tool events."""

    def __init__(self, program_id: str | None = None) -> None:
        self.program_state: ProgramState | None = (
            ProgramState(program_id=program_id) if program_id is not None else None
        )
        self.events: list[DAGEvent] = []

    @property
    def state(self) -> ProgramState:
        if self.program_state is None:
            raise RuntimeError("workflow has not started")
        return self.program_state

    def workflow_start(
        self,
        program_id: str,
        *,
        l0_texts: list[str] | None = None,
        l0_hashes: set[str] | None = None,
        successors: dict[str, tuple[str, ...] | list[str]] | None = None,
        timestamp_ms: float | None = None,
    ) -> ProgramState:
        normalized_successors = {
            node_id: tuple(node_successors)
            for node_id, node_successors in (successors or {}).items()
        }
        hashes = set(l0_hashes or set())
        for text in l0_texts or []:
            hashes.add(stable_content_hash(text))
        self.program_state = ProgramState(
            program_id=program_id,
            workflow_phase=WorkflowPhase.ACTIVE,
            successors=normalized_successors,
            current_l0_hashes=hashes,
        )
        self._record("workflow_start", timestamp_ms=timestamp_ms)
        return self.state

    def workflow_switch(
        self,
        new_program_id: str,
        *,
        l0_texts: list[str] | None = None,
        l0_hashes: set[str] | None = None,
        successors: dict[str, tuple[str, ...] | list[str]] | None = None,
        timestamp_ms: float | None = None,
    ) -> ProgramState:
        if self.program_state is not None:
            self.program_state.workflow_phase = WorkflowPhase.SWITCHING
            self._record(
                "workflow_switch",
                timestamp_ms=timestamp_ms,
                metadata={"new_program_id": new_program_id},
            )
        return self.workflow_start(
            new_program_id,
            l0_texts=l0_texts,
            l0_hashes=l0_hashes,
            successors=successors,
            timestamp_ms=timestamp_ms,
        )

    def node_start(
        self,
        node_id: str,
        *,
        successors: tuple[str, ...] | list[str] | None = None,
        timestamp_ms: float | None = None,
    ) -> ProgramState:
        state = self.state
        state.workflow_phase = WorkflowPhase.ACTIVE
        state.active_node_id = node_id
        state.branch_state[node_id] = "active"
        if successors is not None:
            state.successors[node_id] = tuple(successors)
        self._record("node_start", node_id=node_id, timestamp_ms=timestamp_ms)
        return state

    def node_finish(
        self,
        node_id: str,
        *,
        timestamp_ms: float | None = None,
    ) -> ProgramState:
        state = self.state
        state.finished_nodes.add(node_id)
        state.branch_state[node_id] = "finished"
        if state.active_node_id == node_id:
            state.active_node_id = None
        self._record("node_finish", node_id=node_id, timestamp_ms=timestamp_ms)
        return state

    def llm_finish_with_tool_call(
        self,
        node_id: str,
        *,
        request_id: str,
        tool_name: str | None = None,
        predicted_duration_ms: float | None = None,
        timestamp_ms: float | None = None,
    ) -> ProgramState:
        state = self.state
        state.workflow_phase = WorkflowPhase.TOOL_WAITING
        state.active_node_id = node_id
        state.branch_state[node_id] = "tool_waiting"
        state.tool_records.append(
            ToolRecord(
                node_id=node_id,
                tool_name=tool_name,
                request_id=request_id,
                started_at_ms=timestamp_ms,
                predicted_duration_ms=predicted_duration_ms,
            )
        )
        self._record(
            "llm_finish_with_tool_call",
            node_id=node_id,
            timestamp_ms=timestamp_ms,
            metadata={
                "request_id": request_id,
                "tool_name": tool_name,
                "predicted_duration_ms": predicted_duration_ms,
            },
        )
        return state

    def tool_finish(
        self,
        node_id: str,
        *,
        request_id: str | None = None,
        timestamp_ms: float | None = None,
    ) -> ProgramState:
        state = self.state
        state.workflow_phase = WorkflowPhase.ACTIVE
        for index in range(len(state.tool_records) - 1, -1, -1):
            record = state.tool_records[index]
            if record.node_id != node_id:
                continue
            if request_id is not None and record.request_id != request_id:
                continue
            if record.finished_at_ms is not None:
                continue
            state.tool_records[index] = ToolRecord(
                node_id=record.node_id,
                tool_name=record.tool_name,
                request_id=record.request_id,
                started_at_ms=record.started_at_ms,
                finished_at_ms=timestamp_ms,
                predicted_duration_ms=record.predicted_duration_ms,
                actual_duration_ms=_duration_ms(record.started_at_ms, timestamp_ms),
            )
            break
        state.branch_state[node_id] = "active"
        self._record(
            "tool_finish",
            node_id=node_id,
            timestamp_ms=timestamp_ms,
            metadata={"request_id": request_id},
        )
        return state

    def branch_inactive(
        self,
        node_id: str,
        *,
        reason: str = "branch_inactive",
        timestamp_ms: float | None = None,
    ) -> ProgramState:
        state = self.state
        state.branch_state[node_id] = reason
        if state.active_node_id == node_id:
            state.active_node_id = None
        self._record(
            "branch_inactive",
            node_id=node_id,
            timestamp_ms=timestamp_ms,
            metadata={"reason": reason},
        )
        return state

    def workflow_done(self, *, timestamp_ms: float | None = None) -> ProgramState:
        state = self.state
        state.workflow_phase = WorkflowPhase.DONE
        state.active_node_id = None
        self._record("workflow_done", timestamp_ms=timestamp_ms)
        return state

    def bump_ttl_epoch_for_segments(self, segment_ids: list[str]) -> dict[str, int]:
        state = self.state
        return {
            segment_id: state.bump_ttl_epoch(segment_id)
            for segment_id in segment_ids
        }

    def _record(
        self,
        event_type: str,
        *,
        node_id: str | None = None,
        timestamp_ms: float | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.events.append(
            DAGEvent(
                event_type=event_type,
                program_id=self.state.program_id,
                node_id=node_id,
                timestamp_ms=timestamp_ms,
                metadata=metadata or {},
            )
        )


def _duration_ms(
    started_at_ms: float | None,
    finished_at_ms: float | None,
) -> float | None:
    if started_at_ms is None or finished_at_ms is None:
        return None
    return max(0.0, finished_at_ms - started_at_ms)
