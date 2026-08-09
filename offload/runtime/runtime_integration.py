"""Runtime integration helpers for native metadata and manager actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from offload.core.lifecycle import (
    LifecycleDecision,
    LifecycleDecisionStatus,
    SystemAction,
)
from offload.runtime.manager import AgentKVOffloadManager
from offload.core.metadata_bridge import MetadataBridge
from offload.core.schema import PolicyIntent, SegmentMeta
from offload.runtime.transfer import TransferHandle


NATIVE_METADATA_BIAS_KEYS = {
    "allowed_offload_label_weights",
    "kv_intent_action_counts",
    "kv_policy_scope",
    "kv_prefetch_request",
    "kv_program_id",
    "kv_policy_intents",
    "kv_request_node_id",
    "kv_request_phase",
    "kv_segments",
}

NATIVE_LEGACY_GATE_KEYS = {
    "allowed_offload_labels",
    "dag_preload_event",
    "dag_preload_sources",
    "min_offload_tokens",
    "offload_block_labels",
}


def merge_native_kv_metadata(
    kv_transfer_params: dict[str, Any] | None,
    application_metadata: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge lightweight application bias into native kv_transfer_params."""

    if kv_transfer_params is None and not application_metadata:
        return None
    merged = {
        key: value
        for key, value in dict(kv_transfer_params or {}).items()
        if key not in NATIVE_LEGACY_GATE_KEYS
    }
    if application_metadata:
        merged.update(
            {
                key: value
                for key, value in application_metadata.items()
                if key in NATIVE_METADATA_BIAS_KEYS
            }
        )
    return merged or None


def build_application_kv_metadata(
    *,
    program_id: str,
    segments: list[SegmentMeta],
    intents: list[PolicyIntent],
    bridge: MetadataBridge | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return (bridge or MetadataBridge()).build_request_metadata(
        program_id=program_id,
        segments=segments,
        intents=intents,
        extra=extra,
    )


@dataclass(frozen=True)
class LifecycleExecutionResult:
    decision: LifecycleDecision
    executed: bool
    transfer_handle: TransferHandle | None
    reason: str


class LifecycleActionExecutor:
    """Executes accepted lifecycle decisions against the current manager API."""

    def __init__(self, manager: AgentKVOffloadManager) -> None:
        self.manager = manager

    def execute(
        self,
        decisions: list[LifecycleDecision],
    ) -> list[LifecycleExecutionResult]:
        return [self._execute_one(decision) for decision in decisions]

    def _execute_one(
        self,
        decision: LifecycleDecision,
    ) -> LifecycleExecutionResult:
        if decision.status != LifecycleDecisionStatus.ACCEPTED:
            return LifecycleExecutionResult(
                decision=decision,
                executed=False,
                transfer_handle=None,
                reason=decision.reason,
            )
        request_id = decision.intent.request_id
        logical_block_ids = list(decision.intent.logical_block_ids)
        if decision.system_action == SystemAction.SCHEDULE_D2H:
            handle = self.manager.try_offload(request_id, logical_block_ids)
            return LifecycleExecutionResult(
                decision=decision,
                executed=True,
                transfer_handle=handle,
                reason="manager.try_offload scheduled D2H",
            )
        if decision.system_action == SystemAction.SCHEDULE_H2D:
            handle = self.manager.start_reload(request_id)
            return LifecycleExecutionResult(
                decision=decision,
                executed=True,
                transfer_handle=handle,
                reason="manager.start_reload scheduled H2D",
            )
        if decision.system_action in {
            SystemAction.PROTECT_GPU,
            SystemAction.MARK_RECLAIMABLE,
            SystemAction.RELEASE,
            SystemAction.NOOP,
        }:
            return LifecycleExecutionResult(
                decision=decision,
                executed=False,
                transfer_handle=None,
                reason=f"{decision.system_action.value} recorded; no manager API call",
            )
        return LifecycleExecutionResult(
            decision=decision,
            executed=False,
            transfer_handle=None,
            reason="unsupported lifecycle action",
        )
