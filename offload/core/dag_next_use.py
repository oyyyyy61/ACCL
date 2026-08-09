"""DAG next-use analysis for v3.4 prefetch decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

from offload.core.identity import CacheBlockKey


class DAGNodeKind(str, Enum):
    LLM = "LLM"
    TOOL = "TOOL"
    BRANCH = "BRANCH"
    END = "END"


@dataclass(frozen=True)
class DAGNode:
    node_id: str
    earliest_start_mono: float
    required_cache_block_keys: tuple[CacheBlockKey, ...] = field(default_factory=tuple)
    kind: DAGNodeKind = DAGNodeKind.LLM
    next_node_ids: tuple[str, ...] = field(default_factory=tuple)
    branch_probability: float | None = None

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id is required")
        if self.earliest_start_mono < 0:
            raise ValueError("earliest_start_mono must be non-negative")
        if self.branch_probability is not None and not 0.0 <= self.branch_probability <= 1.0:
            raise ValueError("branch_probability must be in [0, 1]")


@dataclass(frozen=True)
class NextUsePrediction:
    cache_block_key: CacheBlockKey
    lower_bound_mono: float | None
    estimate_mono: float | None
    confidence: float
    has_unknown_next_use: bool = False


class DAGNextUseAnalyzer:
    """Computes conservative next-use lower bounds from a small DAG view."""

    def __init__(self, nodes: Sequence[DAGNode]) -> None:
        self.nodes: dict[str, DAGNode] = {node.node_id: node for node in nodes}
        if len(self.nodes) != len(nodes):
            raise ValueError("duplicate node_id in DAG")

    def predict(
        self,
        cache_block_key: CacheBlockKey,
        *,
        current_node_id: str,
        now_mono: float,
        include_current_node: bool = False,
        unknown_next_use: bool = False,
    ) -> NextUsePrediction:
        reachable = self._reachable(current_node_id, include_start=include_current_node)
        candidate_times = [
            self.nodes[node_id].earliest_start_mono
            for node_id in reachable
            if cache_block_key in self.nodes[node_id].required_cache_block_keys
            and self.nodes[node_id].earliest_start_mono >= now_mono
        ]
        if not candidate_times:
            return NextUsePrediction(cache_block_key, None, None, 0.0, unknown_next_use)
        lower_bound = min(candidate_times)
        estimate = self._weighted_estimate(cache_block_key, candidate_times, reachable)
        confidence = 0.5 if unknown_next_use else 1.0
        return NextUsePrediction(cache_block_key, lower_bound, estimate, confidence, unknown_next_use)

    def predict_many(
        self,
        cache_block_keys: Sequence[CacheBlockKey],
        *,
        current_node_id: str,
        now_mono: float,
        unknown_next_use_keys: Sequence[CacheBlockKey] = (),
    ) -> dict[CacheBlockKey, NextUsePrediction]:
        unknown = set(unknown_next_use_keys)
        return {
            key: self.predict(key, current_node_id=current_node_id, now_mono=now_mono, unknown_next_use=key in unknown)
            for key in cache_block_keys
        }

    def _reachable(self, current_node_id: str, *, include_start: bool) -> tuple[str, ...]:
        if current_node_id not in self.nodes:
            raise KeyError(current_node_id)
        visited: set[str] = set()
        ordered: list[str] = []
        stack = [current_node_id] if include_start else list(reversed(self.nodes[current_node_id].next_node_ids))
        while stack:
            node_id = stack.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            ordered.append(node_id)
            node = self.nodes[node_id]
            for child in reversed(node.next_node_ids):
                if child not in self.nodes:
                    raise KeyError(child)
                stack.append(child)
        return tuple(ordered)

    def _weighted_estimate(self, cache_block_key: CacheBlockKey, candidate_times: list[float], reachable: tuple[str, ...]) -> float:
        weighted_sum = 0.0
        weight_total = 0.0
        for node_id in reachable:
            node = self.nodes[node_id]
            if cache_block_key not in node.required_cache_block_keys:
                continue
            weight = node.branch_probability if node.branch_probability is not None else 1.0
            weighted_sum += node.earliest_start_mono * weight
            weight_total += weight
        if weight_total <= 0:
            return min(candidate_times)
        return weighted_sum / weight_total


def apply_predictions_to_segments(predictions: Mapping[CacheBlockKey, NextUsePrediction], segments_by_block: Mapping[CacheBlockKey, object]) -> None:
    """Updates SegmentMeta-like objects without importing schema-specific types."""

    for cache_block_key, prediction in predictions.items():
        segment = segments_by_block.get(cache_block_key)
        if segment is None:
            continue
        segment.next_use_lower_bound = prediction.lower_bound_mono
        segment.next_use_estimate = prediction.estimate_mono
        segment.next_use_confidence = prediction.confidence
        segment.has_unknown_next_use = prediction.has_unknown_next_use
        segment.policy_input_version += 1
