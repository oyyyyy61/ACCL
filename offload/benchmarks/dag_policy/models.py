"""Shared benchmark data models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from offload.core.types import SegmentType


@dataclass(frozen=True)
class DAGNode:
    node_id: str
    agent_id: str
    node_type: str
    deps: tuple[str, ...]
    segment_text: str = ""
    segment_type: SegmentType = SegmentType.L2_RESUME


@dataclass(frozen=True)
class WorkflowSpec:
    record: dict[str, Any]
    shared_text: str
    shared_token_count: int
    l0_token_count: int
    nodes: list[DAGNode]
    cache_pollution_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class RequestMetric:
    phase: str
    node_id: str
    agent_id: str
    deps: tuple[str, ...]
    prompt_tokens: int
    cached_tokens: int
    computed_prompt_tokens: int
    e2e_latency_ms: float
    ttft_ms: float | None
    output_tokens: int
    native_trace_id: str | None = None
    native_gpu_hit_tokens: int = 0
    native_load_hit_tokens: int = 0
    native_load_scheduled_keys: int = 0
    native_load_completed_keys: int = 0
    native_store_candidate_keys: int = 0
    native_store_scheduled_keys: int = 0
    native_store_completed_keys: int = 0
    native_store_prefix_cache_evict_blocks: int = 0
    native_store_lease_protected_blocks: int = 0
    native_store_tier_distribution_blocks: int = 0
    native_store_tier_distribution_nonempty_blocks: int = 0
    native_store_rejected_gpu_hot_keys: int = 0
    native_store_rejected_keys: int = 0
    native_dag_preload_events: int = 0
    prefetch_mode: str | None = None
    scheduler_prefetch_started: bool = False
    scheduler_prefetch_completed: bool = False
    scheduler_prefetch_reason: str | None = None
    scheduler_prefetch_steps: int = 0
    scheduler_prefetch_loaded_tokens: int = 0
    scheduler_prefetch_coalesced: bool = False
    scheduler_prefetch_partial_coalesced: bool = False
    scheduler_prefetch_coalesced_common_blocks: int = 0
    scheduler_prefetch_coalesced_common_tokens: int = 0
    native_admission_candidates: int = 0
    native_admission_admitted_blocks: int = 0
    native_admission_rejected_near_next_use: int = 0
    native_admission_rejected_negative_benefit: int = 0
    native_admission_rejected_l0_protected: int = 0
    native_admission_rejected_no_budget: int = 0
    native_admission_score_sum: float = 0.0
    native_admission_score_count: int = 0
    native_prefetch_hidden_ratio: float | None = None
    native_prefetch_exposed_ms: float = 0.0
    native_prefetch_saved_recompute_ms: float = 0.0
    native_prefetch_net_benefit_ms: float = 0.0


@dataclass(frozen=True)
class NativeAdmissionDecision:
    labels: list[str]
    candidates: int = 0
    admitted_blocks: int = 0
    rejected_near_next_use: int = 0
    rejected_negative_benefit: int = 0
    rejected_l0_protected: int = 0
    rejected_no_budget: int = 0
    score_sum: float = 0.0
    score_count: int = 0


@dataclass(frozen=True)
class SidecarEvent:
    request_id: str
    node_id: str
    logical_blocks: int
    preloaded_from: tuple[str, ...]
    preloaded_blocks: int
    policy_actions: dict[str, int]
    shared_policy_actions: dict[str, int]
    offloaded_blocks: int
    reloaded_blocks: int
    d2h_ms: float
    h2d_ms: float
    preload_h2d_ms: float
    blocking_h2d_ms: float
    payload_verified: bool


@dataclass(frozen=True)
class PreloadMetric:
    source_request_ids: tuple[str, ...] = ()
    preloaded_blocks: int = 0
    preload_h2d_ms: float = 0.0
    payload_verified: bool = True


@dataclass(frozen=True)
class CachePollutionMetric:
    phase: str
    after_node_id: str
    request_index: int
    prompt_tokens: int
    cached_tokens: int
    computed_prompt_tokens: int
    e2e_latency_ms: float
    output_tokens: int
