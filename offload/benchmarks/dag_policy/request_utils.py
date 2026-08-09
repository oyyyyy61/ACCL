"""Prompt trimming, block labeling, and KV request metadata helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from offload.benchmarks.dag_policy.sidecar import (
    block_tier_profiles_for_prompt,
    effective_segment_types_for_prompt,
)
from offload.core.types import SegmentType
from offload.runtime.runtime_integration import merge_native_kv_metadata

if TYPE_CHECKING:
    from vllm import SamplingParams


@dataclass(frozen=True, slots=True)
class LifecycleRunContext:
    """Complete paper-facing identity shared by requests in one workflow."""

    run_id: str
    phase: str
    workflow_id: str

    def __post_init__(self) -> None:
        for field_name in ("run_id", "phase", "workflow_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string")


def trim_prompt_to_token_budget(
    prompt: str,
    tokenizer: Any,
    max_prompt_tokens: int,
) -> str:
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= max_prompt_tokens:
        return prompt
    return tokenizer.decode(token_ids[:max_prompt_tokens])


def lifecycle_context_from_args(
    args: Any,
    *,
    phase: str,
    workflow_id: str,
) -> LifecycleRunContext | None:
    """Build strict identity only when the benchmark explicitly opts in."""
    enabled = getattr(args, "lifecycle_accounting", False)
    if not isinstance(enabled, bool):
        raise ValueError("lifecycle_accounting must be a bool")
    if not enabled:
        return None
    run_id = getattr(args, "lifecycle_run_id", None)
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("strict lifecycle accounting requires lifecycle_run_id")
    return LifecycleRunContext(
        run_id=run_id,
        phase=phase,
        workflow_id=workflow_id,
    )


def lifecycle_workflow_id_from_record(record: dict[str, Any]) -> str:
    """Return a stable content identity for one dataset workflow record."""
    if not isinstance(record, dict) or not record:
        raise ValueError("strict lifecycle accounting requires a non-empty record")
    try:
        payload = json.dumps(
            record,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    except (TypeError, ValueError) as error:
        raise ValueError("workflow record must be canonical JSON") from error
    return f"record-sha256:{hashlib.sha256(payload).hexdigest()}"


def lifecycle_context_for_workflow(
    args: Any,
    *,
    phase: str,
    workflow: Any,
) -> LifecycleRunContext | None:
    if not getattr(args, "lifecycle_accounting", False):
        return lifecycle_context_from_args(
            args,
            phase=phase,
            workflow_id="disabled",
        )
    record = getattr(workflow, "record", None)
    return lifecycle_context_from_args(
        args,
        phase=phase,
        workflow_id=lifecycle_workflow_id_from_record(record),
    )


def native_block_labels_for_prompt(
    *,
    prompt_tokens: int,
    block_size: int,
    l0_token_count: int,
    shared_token_count: int,
    local_segment_type: SegmentType,
    aggregation: str = "highest",
    softmax_temperature: float = 1.0,
) -> list[str]:
    block_count = max(1, math.ceil(prompt_tokens / block_size))
    return [
        segment_type.value
        for segment_type in effective_segment_types_for_prompt(
            prompt_tokens=prompt_tokens,
            block_count=block_count,
            block_size=block_size,
            l0_token_count=l0_token_count,
            shared_token_count=shared_token_count,
            local_segment_type=local_segment_type,
            aggregation=aggregation,
            softmax_temperature=softmax_temperature,
        )
    ]


def native_block_tier_distribution_for_prompt(
    *,
    prompt_tokens: int,
    block_size: int,
    l0_token_count: int,
    shared_token_count: int,
    local_segment_type: SegmentType,
    aggregation: str = "highest",
    softmax_temperature: float = 1.0,
) -> list[dict[str, Any]]:
    return block_tier_profiles_for_prompt(
        prompt_tokens=prompt_tokens,
        block_count=max(1, math.ceil(prompt_tokens / block_size)),
        block_size=block_size,
        l0_token_count=l0_token_count,
        shared_token_count=shared_token_count,
        local_segment_type=local_segment_type,
        aggregation=aggregation,
        softmax_temperature=softmax_temperature,
    )


def build_kv_transfer_params(
    min_offload_tokens: int | None,
    max_offload_tokens: int | None,
    trace_file: Path | None = None,
    trace_id: str | None = None,
    offload_block_labels: list[str] | None = None,
    offload_block_tier_distribution: list[dict[str, Any]] | None = None,
    allowed_offload_labels: list[str] | None = None,
    dag_preload_event: str | None = None,
    dag_preload_sources: list[str] | None = None,
    application_metadata: dict[str, Any] | None = None,
    tier_namespace: str | None = None,
    evict_after_store_complete: bool = False,
    lifecycle_context: LifecycleRunContext | None = None,
    workflow_terminal: bool = False,
) -> dict[str, Any] | None:
    params: dict[str, Any] = {}
    if max_offload_tokens is not None:
        params["max_offload_tokens"] = max(0, max_offload_tokens)
    if trace_file is not None:
        params["offload_trace_file"] = str(trace_file)
    if trace_id is not None:
        params["offload_trace_id"] = trace_id
    if lifecycle_context is not None:
        if trace_file is None:
            raise ValueError("strict lifecycle accounting requires trace_file")
        if not isinstance(trace_id, str) or not trace_id:
            raise ValueError("strict lifecycle accounting requires trace_id")
        params.update(
            {
                "offload_lifecycle_accounting": True,
                "offload_run_id": lifecycle_context.run_id,
                "offload_phase": lifecycle_context.phase,
                "offload_workflow_id": lifecycle_context.workflow_id,
            }
        )
        if workflow_terminal:
            params["offload_workflow_terminal"] = True
    elif workflow_terminal:
        raise ValueError("workflow_terminal requires strict lifecycle accounting")
    if offload_block_tier_distribution is not None:
        params["offload_block_tier_distribution"] = offload_block_tier_distribution
    if tier_namespace is not None:
        params["offload_tier_namespace"] = tier_namespace
    if evict_after_store_complete:
        params["evict_after_store_complete"] = True
    return merge_native_kv_metadata(params or None, application_metadata)


def with_kv_transfer_params(
    sampling: SamplingParams,
    kv_transfer_params: dict[str, Any] | None,
) -> SamplingParams:
    if kv_transfer_params is None:
        return sampling
    request_sampling = copy.copy(sampling)
    extra_args = dict(getattr(request_sampling, "extra_args", None) or {})
    extra_args["kv_transfer_params"] = kv_transfer_params
    request_sampling.extra_args = extra_args
    return request_sampling
