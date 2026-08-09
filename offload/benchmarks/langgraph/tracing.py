"""LangGraph trace handling and native overlap enrichment."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from offload.benchmarks.dag_policy.models import DAGNode
from pathlib import Path
from typing import Any


def prepare_langgraph_trace_file(args: argparse.Namespace, phase: str) -> Path:
    trace_dir = Path(args.output).parent / "langgraph_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    safe_phase = phase.replace("/", "_").replace(":", "_")
    trace_file = trace_dir / f"{safe_phase}_{time.time_ns()}.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    return trace_file


def summarize_langgraph_trace(rows: list[dict[str, Any]]) -> dict[str, Any]:
    node_counts: dict[str, int] = {}
    wall_by_node: dict[str, list[float]] = {}
    for row in rows:
        graph_node = str(row.get("graph_node"))
        node_counts[graph_node] = node_counts.get(graph_node, 0) + 1
        wall_by_node.setdefault(graph_node, []).append(float(row.get("wall_ms", 0.0)))
    return {
        "events": len(rows),
        "node_counts": node_counts,
        "wall_ms_by_node": {
            node: {
                "sum": round(sum(values), 3),
                "mean": round(statistics.mean(values), 3),
                "max": round(max(values), 3),
            }
            for node, values in sorted(wall_by_node.items())
            if values
        },
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def attach_prefetch_decision_metadata(
    event: dict[str, Any],
    *,
    target_node: DAGNode,
    prefetch_params: dict[str, Any],
) -> None:
    tier_distribution = list(
        prefetch_params.get("offload_block_tier_distribution") or []
    )
    bias_weights = dict(prefetch_params.get("allowed_offload_label_weights") or {})
    event["prefetch_decision"] = {
        "target_node_id": target_node.node_id,
        "target_agent_id": target_node.agent_id,
        "target_node_type": target_node.node_type,
        "target_deps": list(target_node.deps),
        "trace_id": prefetch_params.get("offload_trace_id"),
        "tier_distribution_blocks": len(tier_distribution),
        "bias_weights": bias_weights,
    }


def enrich_overlap_events_with_native_guardrails(
    overlap_events: list[dict[str, Any]],
    native_trace_rows: list[dict[str, Any]],
) -> None:
    rows_by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in native_trace_rows:
        trace_id = row.get("trace_id")
        if isinstance(trace_id, str):
            rows_by_trace[trace_id].append(row)

    for event in overlap_events:
        trace_id = event.get("prefetch_trace_id")
        trace_rows = rows_by_trace.get(trace_id, []) if isinstance(trace_id, str) else []
        lookup_rows = [row for row in trace_rows if row.get("event") == "lookup"]
        load_scheduled_rows = [
            row for row in trace_rows if row.get("event") == "load_scheduled"
        ]
        load_complete_rows = [
            row for row in trace_rows if row.get("event") == "load_complete"
        ]
        decision = event.get("prefetch_decision") or {}
        lookup_gpu_hit_tokens = max(
            (int(row.get("gpu_hit_tokens", 0) or 0) for row in lookup_rows),
            default=0,
        )
        lookup_native_load_hit_tokens = max(
            (
                int(row.get("native_load_hit_tokens", 0) or 0)
                for row in lookup_rows
            ),
            default=0,
        )
        load_scheduled_tokens = max(
            (
                int(row.get("native_load_tokens", 0) or 0)
                for row in load_scheduled_rows
            ),
            default=0,
        )
        lookup_prefetch_hit_tokens = lookup_gpu_hit_tokens + lookup_native_load_hit_tokens
        load_scheduled_keys = sum(
            int(row.get("native_load_keys", 0) or 0) for row in load_scheduled_rows
        )
        load_completed_keys = sum(
            int(row.get("native_load_completed_keys", 0) or 0)
            for row in load_complete_rows
        )

        if event.get("prefetch_completed"):
            outcome = "completed_load"
        elif lookup_gpu_hit_tokens > 0 and lookup_native_load_hit_tokens == 0:
            outcome = "already_gpu"
        elif lookup_native_load_hit_tokens <= 0 and load_scheduled_tokens <= 0:
            outcome = "no_external_kv_hit"
        else:
            outcome = "failed_or_deferred"

        failures = []
        if not trace_rows:
            failures.append("missing_native_trace_rows")
        if decision.get("trace_id") != trace_id:
            failures.append("prefetch_decision_trace_id_mismatch")
        if event.get("prefetch_completed") and load_completed_keys <= 0:
            failures.append("completed_prefetch_without_load_complete")
        loaded_tokens = int(event.get("prefetch_loaded_tokens", 0) or 0)
        expected_loaded_tokens = lookup_prefetch_hit_tokens or load_scheduled_tokens
        if (
            event.get("prefetch_completed")
            and expected_loaded_tokens > 0
            and loaded_tokens != expected_loaded_tokens
        ):
            failures.append("prefetch_loaded_tokens_mismatch")

        event["prefetch_guardrail"] = {
            "outcome": outcome,
            "native_trace_rows": len(trace_rows),
            "lookup_events": len(lookup_rows),
            "load_scheduled_events": len(load_scheduled_rows),
            "load_complete_events": len(load_complete_rows),
            "lookup_gpu_hit_tokens": lookup_gpu_hit_tokens,
            "lookup_native_load_hit_tokens": lookup_native_load_hit_tokens,
            "lookup_prefetch_hit_tokens": lookup_prefetch_hit_tokens,
            "load_scheduled_tokens": load_scheduled_tokens,
            "load_scheduled_keys": load_scheduled_keys,
            "load_completed_keys": load_completed_keys,
            "tier_distribution_blocks": int(
                decision.get("tier_distribution_blocks", 0) or 0
            ),
            "bias_weights": dict(decision.get("bias_weights") or {}),
            "passed": not failures,
            "failures": failures,
        }
