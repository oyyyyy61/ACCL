"""Bridge application-layer schema objects into request metadata dictionaries."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from offload.core.schema import PolicyIntent, SegmentMeta


@dataclass(frozen=True)
class MetadataBridgeConfig:
    intent_key: str = "kv_policy_intents"
    segment_key: str = "kv_segments"
    program_key: str = "kv_program_id"


class MetadataBridge:
    """Serializes SegmentMeta and PolicyIntent into vLLM-visible metadata."""

    def __init__(self, config: MetadataBridgeConfig | None = None) -> None:
        self.config = config or MetadataBridgeConfig()

    def segment_to_metadata(self, segment: SegmentMeta) -> dict[str, Any]:
        return {
            "segment_id": segment.segment_id,
            "program_id": segment.program_id,
            "request_id": segment.request_id,
            "node_id": segment.node_id,
            "task_tier": segment.task_tier.value,
            "workflow_active": segment.workflow_active,
            "reuse_scope": segment.reuse_scope.value,
            "cache_class": segment.cache_class.value,
            "content_hash": segment.content_hash,
            "token_range": _range_to_list(segment.token_range),
            "logical_block_range": _range_to_list(segment.logical_block_range),
            "ttl_start_time": segment.ttl_start_time,
            "ttl_duration": segment.ttl_duration,
            "ttl_deadline": segment.ttl_deadline,
            "ttl_epoch": segment.ttl_epoch,
            "ttl_state": segment.ttl_state.value,
            "next_use_time": segment.next_use_time,
            "next_use_uncertain": segment.next_use_uncertain,
            "prefetch_start": segment.prefetch_start,
            "location": segment.location.value,
            "lifecycle_state": segment.lifecycle_state.value,
            "reclaimable": segment.reclaimable,
            "version": segment.version,
            "ref_count": segment.ref_count,
        }

    def intent_to_metadata(self, intent: PolicyIntent) -> dict[str, Any]:
        return {
            "action": intent.action.value,
            "program_id": intent.program_id,
            "request_id": intent.request_id,
            "segment_id": intent.segment_id,
            "logical_block_ids": list(intent.logical_block_ids),
            "task_tier": intent.task_tier.value,
            "priority": intent.priority,
            "reason": intent.reason,
            "ttl_epoch": intent.ttl_epoch,
            "metadata": dict(intent.metadata),
        }

    def build_request_metadata(
        self,
        *,
        program_id: str,
        segments: list[SegmentMeta],
        intents: list[PolicyIntent],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metadata = dict(extra or {})
        metadata[self.config.program_key] = program_id
        metadata[self.config.segment_key] = [
            self.segment_to_metadata(segment)
            for segment in segments
        ]
        metadata[self.config.intent_key] = [
            self.intent_to_metadata(intent)
            for intent in sorted(intents, key=lambda item: (item.priority, item.segment_id))
        ]
        allowed_counts = Counter(
            intent.task_tier.value
            for intent in intents
            if intent.action.value in {"offload_request", "prefetch_gpu"}
        )
        total_allowed = sum(allowed_counts.values())
        metadata["allowed_offload_label_weights"] = (
            {
                label: count / total_allowed
                for label, count in sorted(allowed_counts.items())
            }
            if total_allowed
            else {}
        )
        return metadata


def _range_to_list(value: tuple[int, int] | None) -> list[int] | None:
    if value is None:
        return None
    return [value[0], value[1]]
