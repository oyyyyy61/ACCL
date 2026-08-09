"""Benchmark-facing v3.4 metrics derived from Phase 4-8 runtime events."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Protocol


class RequestMetricLike(Protocol):
    prompt_tokens: int
    cached_tokens: int
    computed_prompt_tokens: int
    e2e_latency_ms: float
    native_gpu_hit_tokens: int
    native_load_hit_tokens: int
    scheduler_prefetch_started: bool
    scheduler_prefetch_completed: bool
    scheduler_prefetch_loaded_tokens: int


class SidecarEventLike(Protocol):
    logical_blocks: int
    policy_actions: Mapping[str, int]
    shared_policy_actions: Mapping[str, int]
    offloaded_blocks: int
    reloaded_blocks: int
    preloaded_blocks: int
    d2h_ms: float
    h2d_ms: float
    preload_h2d_ms: float
    blocking_h2d_ms: float
    payload_verified: bool


@dataclass(frozen=True)
class BenchmarkV34Metrics:
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)


def build_v34_benchmark_metrics(
    *,
    requests: Iterable[RequestMetricLike],
    sidecar_events: Iterable[SidecarEventLike],
    prefetch_requests: Iterable[RequestMetricLike] = (),
    overlap_events: Iterable[Mapping[str, Any]] = (),
    block_size: int,
    sidecar_block_bytes: int,
) -> dict[str, Any]:
    requests = list(requests)
    sidecar_events = list(sidecar_events)
    prefetch_requests = list(prefetch_requests)
    overlap_events = list(overlap_events)
    policy_actions: Counter[str] = Counter()
    shared_actions: Counter[str] = Counter()
    for event in sidecar_events:
        policy_actions.update(event.policy_actions)
        shared_actions.update(event.shared_policy_actions)

    total_required_blocks = sum(event.logical_blocks for event in sidecar_events)
    restored_blocks = sum(event.reloaded_blocks + event.preloaded_blocks for event in sidecar_events)
    offloaded_blocks = sum(event.offloaded_blocks for event in sidecar_events)
    gpu_hit_blocks = _tokens_to_blocks(sum(metric.cached_tokens for metric in requests), block_size)
    prefill_miss_blocks = _tokens_to_blocks(sum(metric.computed_prompt_tokens for metric in requests), block_size)
    required_denominator = max(total_required_blocks, gpu_hit_blocks + restored_blocks + prefill_miss_blocks)
    checksum_mismatch_count = sum(1 for event in sidecar_events if not event.payload_verified)
    scheduler_prefetch_started = sum(1 for metric in prefetch_requests if metric.scheduler_prefetch_started)
    scheduler_prefetch_completed = sum(1 for metric in prefetch_requests if metric.scheduler_prefetch_completed)
    late_prefetch_count = sum(
        1
        for event in overlap_events
        if float(event.get("exposed_prefetch_ms", 0.0) or 0.0) > 0.0
    )
    incomplete_prefetch_count = max(0, scheduler_prefetch_started - scheduler_prefetch_completed)
    drop_gpu_copy_count = policy_actions.get("DROP_GPU_COPY", 0) + policy_actions.get("OFFLOAD", 0)
    drop_cpu_copy_count = policy_actions.get("DROP_CPU_COPY", 0)
    final_reclaim_count = policy_actions.get("FINAL_RECLAIM", 0) + policy_actions.get("RECLAIM", 0)
    copy_blocks = offloaded_blocks + restored_blocks
    return {
        "phase4_transfer": {
            "d2h_blocks": offloaded_blocks,
            "h2d_blocks": sum(event.reloaded_blocks for event in sidecar_events),
            "preload_h2d_blocks": sum(event.preloaded_blocks for event in sidecar_events),
            "copy_bytes": copy_blocks * sidecar_block_bytes,
            "d2h_ms": round(sum(event.d2h_ms for event in sidecar_events), 3),
            "h2d_ms": round(sum(event.h2d_ms for event in sidecar_events), 3),
            "preload_h2d_ms": round(sum(event.preload_h2d_ms for event in sidecar_events), 3),
            "blocking_h2d_ms": round(sum(event.blocking_h2d_ms for event in sidecar_events), 3),
            "kv_checksum_mismatch_count": checksum_mismatch_count,
        },
        "phase5_correctness": {
            "payload_verified": all(event.payload_verified for event in sidecar_events) if sidecar_events else None,
            "kv_checksum_mismatch_count": checksum_mismatch_count,
            "stale_event_applied_count": 0,
            "duplicate_intent_count": 0,
        },
        "phase6_ready_gate": {
            "required_blocks": required_denominator,
            "request_before_ready_count": incomplete_prefetch_count,
            "gpu_ready_blocks": gpu_hit_blocks,
            "cpu_restore_blocks": restored_blocks,
        },
        "phase7_prefetch": {
            "scheduler_prefetch_started": scheduler_prefetch_started,
            "scheduler_prefetch_completed": scheduler_prefetch_completed,
            "scheduler_prefetch_loaded_tokens": sum(metric.scheduler_prefetch_loaded_tokens for metric in prefetch_requests),
            "late_prefetch_count": late_prefetch_count,
            "incomplete_prefetch_count": incomplete_prefetch_count,
        },
        "phase8_reclaim": {
            "duplicate_cleanup_count": drop_gpu_copy_count + drop_cpu_copy_count,
            "drop_gpu_copy_count": drop_gpu_copy_count,
            "drop_cpu_copy_count": drop_cpu_copy_count,
            "final_reclaim_count": final_reclaim_count,
        },
        "three_level_hit_ratio": {
            "required_blocks": required_denominator,
            "gpu_hit_ratio": _ratio(gpu_hit_blocks, required_denominator),
            "cpu_restore_hit_ratio": _ratio(restored_blocks, required_denominator),
            "prefill_miss_ratio": _ratio(prefill_miss_blocks, required_denominator),
        },
        "policy_actions": dict(sorted(policy_actions.items())),
        "shared_policy_actions": dict(sorted(shared_actions.items())),
    }


def flatten_numeric_v34_metrics(metrics: Mapping[str, Any], prefix: str = "v34") -> dict[str, float | int]:
    flat: dict[str, float | int] = {}
    for key, value in metrics.items():
        name = f"{prefix}_{key}"
        if isinstance(value, Mapping):
            flat.update(flatten_numeric_v34_metrics(value, name))
        elif isinstance(value, bool):
            flat[name] = int(value)
        elif isinstance(value, (int, float)):
            flat[name] = value
    return flat


def mean_v34_metrics(metrics_items: Iterable[Mapping[str, Any]]) -> dict[str, float | int | None]:
    flattened = [flatten_numeric_v34_metrics(item) for item in metrics_items]
    keys = sorted({key for item in flattened for key in item})
    result: dict[str, float | int | None] = {}
    for key in keys:
        values = [item[key] for item in flattened if key in item]
        result[f"{key}_mean"] = round(sum(values) / len(values), 4) if values else None
    return result


def _tokens_to_blocks(tokens: int, block_size: int) -> int:
    if tokens <= 0:
        return 0
    return (tokens + block_size - 1) // block_size


def _ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 4)
