"""Native KV trace file lifecycle, parsing, and aggregation."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from offload.benchmarks.dag_policy.models import RequestMetric


def prepare_native_trace_file(args: argparse.Namespace, phase: str) -> Path:
    trace_dir = Path(args.output).parent / "native_offload_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    safe_phase = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in phase)
    trace_file = trace_dir / f"{safe_phase}_{time.time_ns()}.jsonl"
    if trace_file.exists():
        raise FileExistsError(f"refusing to overwrite native trace: {trace_file}")
    return trace_file


def prepare_overlap_trace_file(args: argparse.Namespace, phase: str) -> Path:
    trace_dir = Path(args.output).parent / "overlap_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    safe_phase = phase.replace("/", "_").replace(":", "_")
    trace_file = trace_dir / f"{safe_phase}_{time.time_ns()}.jsonl"
    if trace_file.exists():
        raise FileExistsError(f"refusing to overwrite overlap trace: {trace_file}")
    return trace_file


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def wait_for_trace_quiescence(
    trace_file: Path,
    *,
    stable_interval_s: float = 0.05,
    timeout_s: float = 1.0,
) -> None:
    if not trace_file.exists():
        return

    deadline = time.monotonic() + timeout_s
    last_size = -1
    stable_since: float | None = None
    while time.monotonic() < deadline:
        try:
            size = trace_file.stat().st_size
        except FileNotFoundError:
            return
        now = time.monotonic()
        if size == last_size:
            if stable_since is None:
                stable_since = now
            elif now - stable_since >= stable_interval_s:
                return
        else:
            last_size = size
            stable_since = None
        time.sleep(0.01)


def read_native_trace(trace_file: Path) -> dict[str, dict[str, int]]:
    trace: dict[str, dict[str, int]] = {}
    if not trace_file.exists():
        return trace
    with trace_file.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            event = json.loads(line)
            trace_id = event.get("trace_id")
            if not isinstance(trace_id, str):
                continue
            stats = trace.setdefault(
                trace_id,
                {
                    "native_gpu_hit_tokens": 0,
                    "native_load_hit_tokens": 0,
                    "native_load_scheduled_keys": 0,
                    "native_load_completed_keys": 0,
                    "native_store_candidate_keys": 0,
                    "native_store_scheduled_keys": 0,
                    "native_store_completed_keys": 0,
                    "native_store_prefix_cache_evict_blocks": 0,
                    "native_store_lease_protected_blocks": 0,
                    "native_store_tier_distribution_blocks": 0,
                    "native_store_tier_distribution_nonempty_blocks": 0,
                    "native_store_rejected_gpu_hot_keys": 0,
                    "native_store_rejected_keys": 0,
                    "native_dag_preload_events": 0,
                    "native_fs_store_scheduled_jobs": 0,
                    "native_fs_store_scheduled_blocks": 0,
                    "native_fs_store_completed_jobs": 0,
                    "native_fs_store_completed_blocks": 0,
                    "native_fs_store_failed_jobs": 0,
                    "native_fs_load_scheduled_jobs": 0,
                    "native_fs_load_scheduled_blocks": 0,
                    "native_fs_load_completed_jobs": 0,
                    "native_fs_load_completed_blocks": 0,
                    "native_fs_load_failed_jobs": 0,
                },
            )
            if event.get("dag_preload_event"):
                stats["native_dag_preload_events"] = 1
            if event.get("event") == "lookup":
                stats["native_gpu_hit_tokens"] = max(
                    stats["native_gpu_hit_tokens"],
                    int(event.get("gpu_hit_tokens", 0) or 0),
                )
                stats["native_load_hit_tokens"] = max(
                    stats["native_load_hit_tokens"],
                    int(event.get("native_load_hit_tokens", 0) or 0),
                )
            elif event.get("event") == "load_scheduled":
                stats["native_load_scheduled_keys"] += int(
                    event.get("native_load_keys", 0) or 0
                )
            elif event.get("event") == "load_complete":
                stats["native_load_completed_keys"] += int(
                    event.get("native_load_completed_keys", 0) or 0
                )
            elif event.get("event") == "store_scheduled":
                stats["native_store_candidate_keys"] += int(
                    event.get("native_store_candidate_keys", 0) or 0
                )
                stats["native_store_scheduled_keys"] += int(
                    event.get("native_store_keys", 0) or 0
                )
                stats["native_store_lease_protected_blocks"] = max(
                    stats["native_store_lease_protected_blocks"],
                    int(event.get("native_store_lease_protected_blocks", 0) or 0),
                )
                stats["native_store_tier_distribution_blocks"] = max(
                    stats["native_store_tier_distribution_blocks"],
                    int(event.get("native_store_tier_distribution_blocks", 0) or 0),
                )
                stats["native_store_tier_distribution_nonempty_blocks"] = max(
                    stats["native_store_tier_distribution_nonempty_blocks"],
                    int(
                        event.get("native_store_tier_distribution_nonempty_blocks", 0)
                        or 0
                    ),
                )
            elif event.get("event") == "store_rejected":
                stats["native_store_candidate_keys"] += int(
                    event.get("native_store_candidate_keys", 0) or 0
                )
                stats["native_store_rejected_keys"] += int(
                    event.get("native_store_candidate_keys", 0) or 0
                )
            elif event.get("event") == "store_rejected_gpu_hot":
                stats["native_store_rejected_gpu_hot_keys"] += int(
                    event.get("native_store_rejected_gpu_hot_keys", 0) or 0
                )
                stats["native_store_tier_distribution_blocks"] = max(
                    stats["native_store_tier_distribution_blocks"],
                    int(event.get("native_store_tier_distribution_blocks", 0) or 0),
                )
                stats["native_store_tier_distribution_nonempty_blocks"] = max(
                    stats["native_store_tier_distribution_nonempty_blocks"],
                    int(
                        event.get("native_store_tier_distribution_nonempty_blocks", 0)
                        or 0
                    ),
                )
            elif event.get("event") == "store_complete":
                stats["native_store_completed_keys"] += int(
                    event.get("native_store_completed_keys", 0) or 0
                )
                stats["native_store_lease_protected_blocks"] = max(
                    stats["native_store_lease_protected_blocks"],
                    int(event.get("native_store_lease_protected_blocks", 0) or 0),
                )
            elif event.get("event") == "store_prefix_cache_evict_requested":
                stats["native_store_prefix_cache_evict_blocks"] += int(
                    event.get("native_store_prefix_cache_evict_blocks", 0) or 0
                )
                stats["native_store_lease_protected_blocks"] = max(
                    stats["native_store_lease_protected_blocks"],
                    int(event.get("native_store_lease_protected_blocks", 0) or 0),
                )
            elif event.get("event") == "fs_store_scheduled":
                stats["native_fs_store_scheduled_jobs"] += 1
                stats["native_fs_store_scheduled_blocks"] += int(
                    event.get("fs_store_blocks", 0) or 0
                )
            elif event.get("event") == "fs_store_complete":
                stats["native_fs_store_completed_jobs"] += 1
                stats["native_fs_store_completed_blocks"] += int(
                    event.get("fs_store_blocks", 0) or 0
                )
                if not event.get("fs_store_success", False):
                    stats["native_fs_store_failed_jobs"] += 1
            elif event.get("event") == "fs_load_scheduled":
                stats["native_fs_load_scheduled_jobs"] += 1
                stats["native_fs_load_scheduled_blocks"] += int(
                    event.get("fs_load_blocks", 0) or 0
                )
            elif event.get("event") == "fs_load_complete":
                stats["native_fs_load_completed_jobs"] += 1
                stats["native_fs_load_completed_blocks"] += int(
                    event.get("fs_load_blocks", 0) or 0
                )
                if not event.get("fs_load_success", False):
                    stats["native_fs_load_failed_jobs"] += 1
    return trace


def attach_native_trace(
    metrics: list[RequestMetric],
    trace: dict[str, dict[str, int]],
) -> list[RequestMetric]:
    enriched = []
    for metric in metrics:
        stats = trace.get(metric.native_trace_id or "", {})
        enriched.append(
            replace(
                metric,
                native_gpu_hit_tokens=stats.get("native_gpu_hit_tokens", 0),
                native_load_hit_tokens=stats.get("native_load_hit_tokens", 0),
                native_load_scheduled_keys=stats.get("native_load_scheduled_keys", 0),
                native_load_completed_keys=stats.get("native_load_completed_keys", 0),
                native_store_candidate_keys=stats.get("native_store_candidate_keys", 0),
                native_store_scheduled_keys=stats.get("native_store_scheduled_keys", 0),
                native_store_completed_keys=stats.get("native_store_completed_keys", 0),
                native_store_prefix_cache_evict_blocks=stats.get(
                    "native_store_prefix_cache_evict_blocks", 0
                ),
                native_store_lease_protected_blocks=stats.get(
                    "native_store_lease_protected_blocks", 0
                ),
                native_store_tier_distribution_blocks=stats.get(
                    "native_store_tier_distribution_blocks", 0
                ),
                native_store_tier_distribution_nonempty_blocks=stats.get(
                    "native_store_tier_distribution_nonempty_blocks", 0
                ),
                native_store_rejected_gpu_hot_keys=stats.get(
                    "native_store_rejected_gpu_hot_keys", 0
                ),
                native_store_rejected_keys=stats.get("native_store_rejected_keys", 0),
                native_dag_preload_events=stats.get("native_dag_preload_events", 0),
            )
        )
    return enriched


def summarize_native_trace(trace: dict[str, dict[str, int]]) -> dict[str, int]:
    keys = [
        "native_gpu_hit_tokens",
        "native_load_hit_tokens",
        "native_load_scheduled_keys",
        "native_load_completed_keys",
        "native_store_candidate_keys",
        "native_store_scheduled_keys",
        "native_store_completed_keys",
        "native_store_prefix_cache_evict_blocks",
        "native_store_lease_protected_blocks",
        "native_store_tier_distribution_blocks",
        "native_store_tier_distribution_nonempty_blocks",
        "native_store_rejected_gpu_hot_keys",
        "native_store_rejected_keys",
        "native_dag_preload_events",
        "native_fs_store_scheduled_jobs",
        "native_fs_store_scheduled_blocks",
        "native_fs_store_completed_jobs",
        "native_fs_store_completed_blocks",
        "native_fs_store_failed_jobs",
        "native_fs_load_scheduled_jobs",
        "native_fs_load_scheduled_blocks",
        "native_fs_load_completed_jobs",
        "native_fs_load_completed_blocks",
        "native_fs_load_failed_jobs",
    ]
    return {key: sum(stats.get(key, 0) for stats in trace.values()) for key in keys} | {
        "traced_requests": len(trace)
    }
