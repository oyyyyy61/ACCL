"""Estimate recompute savings from shared-prefix protection."""

from dataclasses import dataclass

from offload.integrations.token_mapping import TokenBlockMapping
from offload.core.types import SegmentType


@dataclass(frozen=True)
class SharedPrefixSavings:
    shared_token_count: int
    protected_block_count: int
    baseline_recompute_tokens: int
    protected_recompute_tokens: int
    saved_recompute_tokens: int
    saved_ratio: float


def estimate_shared_prefix_savings(
    mapping: TokenBlockMapping,
    reuse_count: int,
) -> SharedPrefixSavings:
    """Compare immediate eviction with protecting L0/L1 shared prefix blocks."""

    if reuse_count <= 0:
        raise ValueError("reuse_count must be positive")

    shared_token_count = sum(
        span.token_count
        for span in mapping.segment_spans
        if span.segment_type in {SegmentType.L0, SegmentType.L1}
    )
    protected_block_count = sum(
        1
        for block in mapping.block_spans
        if block.primary_segment_type in {SegmentType.L0, SegmentType.L1}
    )
    baseline_recompute_tokens = shared_token_count * reuse_count
    protected_recompute_tokens = 0
    saved_recompute_tokens = baseline_recompute_tokens - protected_recompute_tokens
    saved_ratio = (
        saved_recompute_tokens / baseline_recompute_tokens
        if baseline_recompute_tokens
        else 0.0
    )
    return SharedPrefixSavings(
        shared_token_count=shared_token_count,
        protected_block_count=protected_block_count,
        baseline_recompute_tokens=baseline_recompute_tokens,
        protected_recompute_tokens=protected_recompute_tokens,
        saved_recompute_tokens=saved_recompute_tokens,
        saved_ratio=round(saved_ratio, 4),
    )
