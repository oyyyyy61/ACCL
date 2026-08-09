"""Explicit projections from legacy/application objects into v3.4 identity.

These helpers do not retain mutable state.  The returned v3.4 objects are the
only canonical lifecycle objects; legacy objects remain boundary inputs.
"""

from __future__ import annotations

from offload.core.identity import CacheBlockKey, ExecutionBlockRef
from offload.core.schema import (
    CacheClass as ApplicationCacheClass,
)
from offload.core.schema import (
    ReuseScope as ApplicationReuseScope,
)
from offload.core.schema import (
    SegmentMeta as ApplicationSegmentMeta,
)
from offload.core.segment_binding import (
    RetentionClass,
    ReuseScope,
    SegmentBinding,
    SegmentMeta,
    SourceType,
    TaskTier,
)
from offload.core.types import KVBlockEntry, SegmentType

_TASK_TIER = {
    SegmentType.L0: TaskTier.L0,
    SegmentType.L1: TaskTier.L1,
    SegmentType.L2_RESUME: TaskTier.L2,
    SegmentType.L2_HISTORY: TaskTier.L2,
    SegmentType.L2_DEAD: TaskTier.L2,
}

_RETENTION_CLASS = {
    ApplicationCacheClass.CURRENT_WORKFLOW: RetentionClass.CURRENT_WORKFLOW,
    ApplicationCacheClass.GLOBAL_CACHE: RetentionClass.GLOBAL_CACHE,
    ApplicationCacheClass.POST_WORKFLOW_COLD: RetentionClass.POST_WORKFLOW_COLD,
    ApplicationCacheClass.RECLAIMABLE: RetentionClass.CACHE_EVICTABLE,
}

_REUSE_SCOPE = {
    ApplicationReuseScope.GLOBAL: ReuseScope.GLOBAL_CANDIDATE,
    ApplicationReuseScope.WORKFLOW_LOCAL: ReuseScope.WORKFLOW_LOCAL,
    # The legacy schema has no branch identity field.  A request-local
    # projection prevents accidental sharing across branches.
    ApplicationReuseScope.BRANCH_LOCAL: ReuseScope.REQUEST_LOCAL,
}


def cache_block_key_from_trusted_identity(
    *,
    block_hash: str,
    parent_block_hash: str | None,
    model_fingerprint: str,
    tokenizer_fingerprint: str,
    lora_or_adapter_fingerprint: str | None,
    block_size: int,
    kv_dtype: str,
    prefix_cache_salt: str | None = None,
) -> CacheBlockKey:
    """Construct canonical content identity from a complete trusted tuple."""

    return CacheBlockKey(
        block_hash=block_hash,
        parent_block_hash=parent_block_hash,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        lora_or_adapter_fingerprint=lora_or_adapter_fingerprint,
        block_size=block_size,
        kv_dtype=kv_dtype,
        prefix_cache_salt=prefix_cache_salt,
    )


def execution_block_ref_from_legacy(
    entry: KVBlockEntry,
    *,
    sequence_id: str,
) -> ExecutionBlockRef:
    """Project one request-local legacy block reference into v3.4 identity."""

    return ExecutionBlockRef(
        sequence_id=sequence_id,
        logical_block_index=entry.logical_block_id,
        request_id=entry.request_id,
    )


def segment_meta_from_application(
    segment: ApplicationSegmentMeta,
    *,
    workflow_id: str,
    workflow_epoch: int,
    semantic_segment_id: str,
    source_type: SourceType,
    node_id: str | None = None,
) -> SegmentMeta:
    """Project application metadata without treating it as residency state."""

    resolved_node_id = node_id or segment.node_id
    if not resolved_node_id:
        raise ValueError("node_id is required for canonical SegmentMeta")
    if not semantic_segment_id:
        raise ValueError("semantic_segment_id is required")
    if segment.token_range is None:
        raise ValueError("token_range is required for canonical SegmentMeta")

    retention_class = _RETENTION_CLASS[segment.cache_class]
    semantic_dead = segment.task_tier == SegmentType.L2_DEAD
    if semantic_dead:
        retention_class = RetentionClass.SEMANTIC_DEAD
    next_use_known = (
        segment.next_use_time is not None and not segment.next_use_uncertain
    )
    return SegmentMeta(
        segment_id=segment.segment_id,
        semantic_segment_id=semantic_segment_id,
        program_id=segment.program_id,
        workflow_id=workflow_id,
        workflow_epoch=workflow_epoch,
        request_id=segment.request_id,
        node_id=resolved_node_id,
        source_type=source_type,
        reuse_scope=_REUSE_SCOPE[segment.reuse_scope],
        token_range=segment.token_range,
        task_tier=_TASK_TIER[segment.task_tier],
        tier_reason="application_schema_projection",
        retention_class=retention_class,
        next_use_lower_bound=segment.next_use_time if next_use_known else None,
        next_use_estimate=segment.next_use_time if next_use_known else None,
        next_use_confidence=1.0 if next_use_known else 0.0,
        has_unknown_next_use=not next_use_known,
        semantic_dead=semantic_dead,
        policy_input_version=segment.version,
    )


def segment_binding_from_legacy(
    entry: KVBlockEntry,
    *,
    canonical_segment: SegmentMeta,
    cache_block_key: CacheBlockKey,
    sequence_id: str,
    binding_id: str,
    created_at_mono: float = 0.0,
) -> SegmentBinding:
    """Create a canonical binding while preserving request-local identity."""

    if entry.request_id != canonical_segment.request_id:
        raise ValueError("legacy entry and canonical segment request_id differ")
    execution_ref = execution_block_ref_from_legacy(entry, sequence_id=sequence_id)
    return SegmentBinding(
        binding_id=binding_id,
        segment_id=canonical_segment.segment_id,
        semantic_segment_id=canonical_segment.semantic_segment_id,
        request_id=canonical_segment.request_id,
        program_id=canonical_segment.program_id,
        workflow_id=canonical_segment.workflow_id,
        workflow_epoch=canonical_segment.workflow_epoch,
        execution_block_refs=[execution_ref],
        cache_block_keys=[cache_block_key],
        created_at_mono=created_at_mono,
    )
