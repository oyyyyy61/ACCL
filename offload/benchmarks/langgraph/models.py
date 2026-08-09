"""LangGraph benchmark state models."""

from __future__ import annotations

from offload.benchmarks.dag_policy.models import RequestMetric
from typing import (
    Any,
    TypedDict,
)


class LangGraphState(TypedDict, total=False):
    outputs_by_node: dict[str, str]
    tool_results: dict[str, Any]
    branch_tasks: dict[str, str]
    metrics: list[RequestMetric]
    prefetch_metrics: list[RequestMetric]
    sidecar_events: list[Any]
    overlap_events: list[dict[str, Any]]
    prefetch_audit_events: list[dict[str, Any]]
    dag_trace: list[dict[str, Any]]
    prefetched_node_ids: set[str]
    prefetch_shared_residency: str
