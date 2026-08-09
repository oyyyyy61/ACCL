import pytest

from offload.core.schema import (
    CacheClass,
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
    SourceType,
    TaskTier,
)
from offload.core.types import KVBlockEntry, KVLocation, SegmentType
from offload.core.v34_schema_adapters import (
    cache_block_key_from_trusted_identity,
    segment_binding_from_legacy,
    segment_meta_from_application,
)


def legacy_entry(request_id: str = "request") -> KVBlockEntry:
    return KVBlockEntry(
        request_id=request_id,
        agent_id="agent",
        logical_block_id=3,
        location=KVLocation.GPU,
        gpu_block_id=7,
        cpu_block_id=None,
        segment_type=SegmentType.L2_DEAD,
        ref_count=1,
        version=4,
    )


def application_segment(request_id: str = "request") -> ApplicationSegmentMeta:
    return ApplicationSegmentMeta(
        segment_id="segment",
        program_id="program",
        request_id=request_id,
        node_id="node",
        task_tier=SegmentType.L2_DEAD,
        reuse_scope=ApplicationReuseScope.BRANCH_LOCAL,
        cache_class=CacheClass.RECLAIMABLE,
        content_hash="insufficient-by-itself",
        token_range=(16, 32),
        logical_block_range=(3, 4),
        next_use_uncertain=True,
        version=4,
    )


def test_legacy_and_application_projection_uses_one_canonical_model():
    key = cache_block_key_from_trusted_identity(
        block_hash="hash",
        parent_block_hash="parent",
        model_fingerprint="model",
        tokenizer_fingerprint="tokenizer",
        lora_or_adapter_fingerprint=None,
        block_size=16,
        kv_dtype="fp16",
        prefix_cache_salt="tenant",
    )
    canonical_segment = segment_meta_from_application(
        application_segment(),
        workflow_id="workflow",
        workflow_epoch=2,
        semantic_segment_id="semantic",
        source_type=SourceType.BRANCH_LOCAL_CONTEXT,
    )
    canonical_binding = segment_binding_from_legacy(
        legacy_entry(),
        canonical_segment=canonical_segment,
        cache_block_key=key,
        sequence_id="sequence",
        binding_id="binding",
        created_at_mono=1.0,
    )

    assert canonical_segment.task_tier == TaskTier.L2
    assert canonical_segment.retention_class == RetentionClass.SEMANTIC_DEAD
    assert canonical_segment.reuse_scope == ReuseScope.REQUEST_LOCAL
    assert canonical_segment.semantic_dead
    assert canonical_segment.has_unknown_next_use
    assert canonical_binding.cache_block_keys == [key]
    assert canonical_binding.execution_block_refs[0].logical_block_index == 3
    assert canonical_binding.execution_block_refs[0].request_id == "request"


def test_projection_rejects_missing_identity_or_cross_request_binding():
    segment_without_range = application_segment()
    segment_without_range.token_range = None
    with pytest.raises(ValueError, match="token_range"):
        segment_meta_from_application(
            segment_without_range,
            workflow_id="workflow",
            workflow_epoch=1,
            semantic_segment_id="semantic",
            source_type=SourceType.USER_INPUT,
        )

    canonical_segment = segment_meta_from_application(
        application_segment(),
        workflow_id="workflow",
        workflow_epoch=1,
        semantic_segment_id="semantic",
        source_type=SourceType.USER_INPUT,
    )
    key = cache_block_key_from_trusted_identity(
        block_hash="hash",
        parent_block_hash=None,
        model_fingerprint="model",
        tokenizer_fingerprint="tokenizer",
        lora_or_adapter_fingerprint=None,
        block_size=16,
        kv_dtype="fp16",
    )
    with pytest.raises(ValueError, match="request_id differ"):
        segment_binding_from_legacy(
            legacy_entry("different-request"),
            canonical_segment=canonical_segment,
            cache_block_key=key,
            sequence_id="sequence",
            binding_id="binding",
        )
