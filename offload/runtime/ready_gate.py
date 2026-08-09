"""GPU_READY gate for v3.4 request admission."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from offload.runtime.execution_table import ExecutionBlockTable
from offload.core.identity import CacheBlockKey, ExecutionBlockRef
from offload.runtime.metrics_v34 import V34Metrics
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable


@dataclass(frozen=True)
class ReadyGateResult:
    runnable: bool
    missing_gpu_ready: tuple[CacheBlockKey, ...] = field(default_factory=tuple)
    missing_execution_mapping: tuple[ExecutionBlockRef, ...] = field(default_factory=tuple)


class GPUReadyGate:
    """Checks that required blocks have GPU data and committed execution mapping."""

    def __init__(self, residency_table: StaticResidencyTable, *, execution_table: ExecutionBlockTable | None = None, metrics: V34Metrics | None = None) -> None:
        self.residency_table = residency_table
        self.execution_table = execution_table
        self.metrics = metrics

    def evaluate(
        self,
        required_cache_block_keys: Sequence[CacheBlockKey],
        *,
        execution_refs_by_block: Mapping[CacheBlockKey, Sequence[ExecutionBlockRef]] | None = None,
    ) -> ReadyGateResult:
        missing_gpu_ready: list[CacheBlockKey] = []
        missing_execution_mapping: list[ExecutionBlockRef] = []
        execution_refs_by_block = execution_refs_by_block or {}
        for cache_block_key in required_cache_block_keys:
            record = self.residency_table.get(cache_block_key)
            gpu_ready = (
                record.state in {ResidencyState.GPU_ONLY, ResidencyState.GPU_AND_CPU}
                and record.gpu_copy_valid
                and record.execution_mapping_ready
                and record.gpu_replica is not None
            )
            if not gpu_ready:
                missing_gpu_ready.append(cache_block_key)
                continue
            if self.execution_table is None:
                continue
            for ref in execution_refs_by_block.get(cache_block_key, ()):  # request-local refs
                if not self.execution_table.is_ready(ref, cache_block_key, record.gpu_replica):
                    missing_execution_mapping.append(ref)
        runnable = not missing_gpu_ready and not missing_execution_mapping
        if not runnable and self.metrics is not None:
            self.metrics.record_request_before_ready()
        return ReadyGateResult(
            runnable=runnable,
            missing_gpu_ready=tuple(missing_gpu_ready),
            missing_execution_mapping=tuple(missing_execution_mapping),
        )
