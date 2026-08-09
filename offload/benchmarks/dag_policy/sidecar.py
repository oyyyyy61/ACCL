"""Sidecar KV migration simulator and block-tier labeling."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from collections import Counter
from typing import Any

from offload.benchmarks.dag_policy.models import (
    DAGNode,
    PreloadMetric,
    SidecarEvent,
    WorkflowSpec,
)
from offload.benchmarks.shared_prefix_policy import (
    SharedPrefixPolicy,
    SharedPrefixPolicyConfig,
)
from offload.core.policy import OffloadPolicyConfig
from offload.core.types import SegmentType
from offload.runtime.cpu_block_buffer import CPUBlockBuffer
from offload.runtime.gpu_allocator import InMemoryGPUBlockAllocator
from offload.runtime.manager import AgentKVOffloadManager
from offload.runtime.transfer import TransferHandle
from offload.runtime.vllm_adapter import VLLMOffloadAdapter


class SidecarRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cpu_buffer = CPUBlockBuffer(
            num_blocks=args.sidecar_cpu_blocks,
            block_size_bytes=args.sidecar_block_bytes,
        )
        self.gpu_allocator = InMemoryGPUBlockAllocator(
            num_blocks=args.sidecar_gpu_blocks,
            block_size_bytes=args.sidecar_block_bytes,
        )
        manager = AgentKVOffloadManager(
            cpu_buffer=self.cpu_buffer,
            gpu_allocator=self.gpu_allocator,
            offload_policy=OffloadPolicyConfig(
                min_predicted_tool_ms=1.0,
                gpu_pressure_threshold=0.8,
                l2_history_pressure_threshold=0.5,
                protect_shared_blocks=True,
            ),
        )
        self.adapter = VLLMOffloadAdapter(manager)
        self.shared_policy = SharedPrefixPolicy(
            SharedPrefixPolicyConfig(protect_threshold=0.80)
        )
        self._pending_preload_by_node: dict[str, tuple[str, dict[int, bytes]]] = {}

    def preload_for_node(self, node: DAGNode) -> PreloadMetric:
        if not self.args.sidecar_preload:
            return PreloadMetric()
        source_request_ids: list[str] = []
        preloaded_blocks = 0
        preload_h2d_ms = 0.0
        payload_verified = True
        for dep_node_id in node.deps:
            pending = self._pending_preload_by_node.pop(dep_node_id, None)
            if pending is None:
                continue
            request_id, expected_payloads = pending
            reload_handle = self.adapter.on_call_finish(request_id)
            if reload_handle is not None:
                preloaded_blocks += len(reload_handle.logical_block_ids)
                preload_h2d_ms += self._complete_ms(reload_handle)
            self.adapter.admit_request(request_id)
            payload_verified = payload_verified and self._verify_gpu_payloads(
                request_id, expected_payloads
            )
            source_request_ids.append(request_id)
        return PreloadMetric(
            source_request_ids=tuple(source_request_ids),
            preloaded_blocks=preloaded_blocks,
            preload_h2d_ms=round(preload_h2d_ms, 3),
            payload_verified=payload_verified,
        )

    def process_node(
        self,
        *,
        phase: str,
        node: DAGNode,
        prompt_tokens: int,
        workflow: WorkflowSpec,
        preload_metric: PreloadMetric,
    ) -> SidecarEvent:
        request_id = f"{phase}:{node.node_id}"
        block_count = max(1, math.ceil(prompt_tokens / self.args.block_size))
        gpu_block_ids = self.gpu_allocator.allocate(block_count)
        expected_payloads: dict[int, bytes] = {}
        for logical_block_id, gpu_block_id in enumerate(gpu_block_ids):
            payload = make_payload(
                request_id, logical_block_id, self.args.sidecar_block_bytes
            )
            expected_payloads[logical_block_id] = payload
            self.gpu_allocator.seed_block(gpu_block_id, payload)

        segment_types = segment_types_for_prompt(
            block_count=block_count,
            block_size=self.args.block_size,
            l0_token_count=workflow.l0_token_count,
            shared_token_count=workflow.shared_token_count,
            local_segment_type=node.segment_type,
        )
        ref_counts = [
            len(workflow.nodes)
            if segment_type in {SegmentType.L0, SegmentType.L1}
            else 1
            for segment_type in segment_types
        ]
        self.adapter.register_request_from_block_table(
            request_id=request_id,
            agent_id=node.agent_id,
            block_table=gpu_block_ids,
            segment_types=segment_types,
            ref_counts=ref_counts,
        )

        entries = self.adapter.manager.location_table.entries_for_request(request_id)
        recompute_cost = {
            entry.logical_block_id: self.args.block_size * max(1, entry.ref_count - 1)
            for entry in entries
        }
        shared_decisions = self.shared_policy.decide_many(
            entries,
            recompute_cost_by_logical_id=recompute_cost,
            gpu_pressure=self.args.gpu_pressure,
        )
        shared_actions = Counter(
            decision.action_hint.value for decision in shared_decisions
        )

        layered_decisions = self.adapter.manager.segment_decisions(
            request_id,
            predicted_tool_ms=self.args.predicted_tool_ms,
            gpu_pressure=self.args.gpu_pressure,
        )
        policy_actions = Counter(
            decision.action.value for decision in layered_decisions
        )

        handle = self.adapter.on_call_start(
            request_id,
            predicted_tool_ms=self.args.predicted_tool_ms,
            gpu_pressure=self.args.gpu_pressure,
        )
        d2h_ms, h2d_ms = 0.0, 0.0
        offloaded_blocks = 0
        reloaded_blocks = 0
        if handle is not None:
            offloaded_blocks = len(handle.logical_block_ids)
            d2h_ms = self._complete_ms(handle)

        if self.args.sidecar_preload and handle is not None:
            payload_verified = self._verify_cpu_payloads(request_id, expected_payloads)
            self._pending_preload_by_node[node.node_id] = (
                request_id,
                expected_payloads,
            )
        else:
            reload_handle = self.adapter.on_call_finish(request_id)
            if reload_handle is not None:
                reloaded_blocks = len(reload_handle.logical_block_ids)
                h2d_ms = self._complete_ms(reload_handle)
            self.adapter.admit_request(request_id)
            payload_verified = self._verify_gpu_payloads(request_id, expected_payloads)

        return SidecarEvent(
            request_id=request_id,
            node_id=node.node_id,
            logical_blocks=block_count,
            preloaded_from=preload_metric.source_request_ids,
            preloaded_blocks=preload_metric.preloaded_blocks,
            policy_actions=dict(sorted(policy_actions.items())),
            shared_policy_actions=dict(sorted(shared_actions.items())),
            offloaded_blocks=offloaded_blocks,
            reloaded_blocks=reloaded_blocks,
            d2h_ms=round(d2h_ms, 3),
            h2d_ms=round(h2d_ms, 3),
            preload_h2d_ms=preload_metric.preload_h2d_ms,
            blocking_h2d_ms=preload_metric.preload_h2d_ms,
            payload_verified=payload_verified and preload_metric.payload_verified,
        )

    def _complete_ms(self, handle: TransferHandle) -> float:
        started = time.perf_counter()
        follow_up = self.adapter.on_transfer_complete(handle.transfer_id)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if follow_up is not None:
            elapsed_ms += self._complete_ms(follow_up)
        return elapsed_ms

    def _verify_gpu_payloads(
        self,
        request_id: str,
        expected_payloads: dict[int, bytes],
    ) -> bool:
        for entry in self.adapter.manager.location_table.entries_for_request(
            request_id
        ):
            if entry.gpu_block_id is None:
                return False
            payload = self.gpu_allocator.read_block(entry.gpu_block_id)
            if payload != expected_payloads[entry.logical_block_id]:
                return False
        return True

    def _verify_cpu_payloads(
        self,
        request_id: str,
        expected_payloads: dict[int, bytes],
    ) -> bool:
        for entry in self.adapter.manager.location_table.entries_for_request(
            request_id
        ):
            if entry.cpu_block_id is None:
                continue
            payload = bytes(self.cpu_buffer.get(entry.cpu_block_id).payload)
            if payload != expected_payloads[entry.logical_block_id]:
                return False
        return True


def make_payload(request_id: str, logical_block_id: int, size: int) -> bytes:
    seed = hashlib.sha256(f"{request_id}:{logical_block_id}".encode()).digest()
    repeats = math.ceil(size / len(seed))
    return (seed * repeats)[:size]


def segment_types_for_prompt(
    *,
    block_count: int,
    block_size: int,
    l0_token_count: int,
    shared_token_count: int,
    local_segment_type: SegmentType,
) -> list[SegmentType]:
    segment_types: list[SegmentType] = []
    for block_id in range(block_count):
        start_token = block_id * block_size
        if start_token < l0_token_count:
            segment_types.append(SegmentType.L0)
        elif start_token < shared_token_count:
            segment_types.append(SegmentType.L1)
        else:
            segment_types.append(local_segment_type)
    return segment_types


TIER_SOFTMAX_PRIOR = {
    SegmentType.L0: 3.0,
    SegmentType.L1: 2.0,
    SegmentType.L2_RESUME: 1.0,
    SegmentType.L2_HISTORY: 0.0,
    SegmentType.L2_DEAD: -1.0,
}


def _segment_type_for_token(
    token_index: int,
    *,
    l0_token_count: int,
    shared_token_count: int,
    local_segment_type: SegmentType,
) -> SegmentType:
    if token_index < l0_token_count:
        return SegmentType.L0
    if token_index < shared_token_count:
        return SegmentType.L1
    return local_segment_type


def block_tier_profiles_for_prompt(
    *,
    prompt_tokens: int,
    block_count: int,
    block_size: int,
    l0_token_count: int,
    shared_token_count: int,
    local_segment_type: SegmentType,
    aggregation: str = "highest",
    softmax_temperature: float = 1.0,
) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    effective_types = effective_segment_types_for_prompt(
        prompt_tokens=prompt_tokens,
        block_count=block_count,
        block_size=block_size,
        l0_token_count=l0_token_count,
        shared_token_count=shared_token_count,
        local_segment_type=local_segment_type,
        aggregation=aggregation,
        softmax_temperature=softmax_temperature,
    )
    for block_id, effective_type in enumerate(effective_types):
        block_start = block_id * block_size
        block_end = min(prompt_tokens, block_start + block_size)
        if block_end <= block_start:
            block_end = block_start + block_size
        counts: Counter[str] = Counter()
        for token_index in range(block_start, block_end):
            counts[
                _segment_type_for_token(
                    token_index,
                    l0_token_count=l0_token_count,
                    shared_token_count=shared_token_count,
                    local_segment_type=local_segment_type,
                ).value
            ] += 1
        total = sum(counts.values()) or block_size
        weights = _softmax_tier_weights(
            counts,
            total=total,
            temperature=softmax_temperature,
        )
        profiles.append(
            {
                "block_index": block_id,
                "effective_label": effective_type.value,
                "aggregation": aggregation,
                "token_counts": dict(sorted(counts.items())),
                "softmax_weights": weights,
            }
        )
    return profiles


def effective_segment_types_for_prompt(
    *,
    prompt_tokens: int,
    block_count: int,
    block_size: int,
    l0_token_count: int,
    shared_token_count: int,
    local_segment_type: SegmentType,
    aggregation: str = "highest",
    softmax_temperature: float = 1.0,
) -> list[SegmentType]:
    if aggregation not in {"highest", "softmax"}:
        raise ValueError(f"unknown native block tier aggregation: {aggregation!r}")
    if aggregation == "highest":
        return segment_types_for_prompt(
            block_count=block_count,
            block_size=block_size,
            l0_token_count=l0_token_count,
            shared_token_count=shared_token_count,
            local_segment_type=local_segment_type,
        )

    effective: list[SegmentType] = []
    for block_id in range(block_count):
        block_start = block_id * block_size
        block_end = min(prompt_tokens, block_start + block_size)
        if block_end <= block_start:
            block_end = block_start + block_size
        counts: Counter[str] = Counter()
        for token_index in range(block_start, block_end):
            counts[
                _segment_type_for_token(
                    token_index,
                    l0_token_count=l0_token_count,
                    shared_token_count=shared_token_count,
                    local_segment_type=local_segment_type,
                ).value
            ] += 1
        weights = _softmax_tier_weights(
            counts,
            total=sum(counts.values()) or block_size,
            temperature=softmax_temperature,
        )
        effective_label = max(
            weights,
            key=lambda label: (
                weights[label],
                counts[label],
                TIER_SOFTMAX_PRIOR.get(SegmentType(label), -10.0),
            ),
        )
        effective.append(SegmentType(effective_label))
    return effective


def _softmax_tier_weights(
    counts: Counter[str],
    *,
    total: int,
    temperature: float,
) -> dict[str, float]:
    if not counts:
        return {}
    temperature = max(1e-6, float(temperature or 1.0))
    logits: dict[str, float] = {}
    for label, count in counts.items():
        tier = SegmentType(label)
        fraction = max(1e-12, float(count) / max(1, total))
        logits[label] = (math.log(fraction) + TIER_SOFTMAX_PRIOR[tier]) / temperature
    max_logit = max(logits.values())
    exp_values = {label: math.exp(value - max_logit) for label, value in logits.items()}
    denom = sum(exp_values.values()) or 1.0
    return {
        label: round(value / denom, 6) for label, value in sorted(exp_values.items())
    }
