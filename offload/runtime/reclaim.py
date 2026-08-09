"""Duplicate cleanup and final reclaim helpers for v3.4."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from offload.core.identity import CacheBlockKey, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable


class CleanupAction(str, Enum):
    KEEP = "KEEP"
    DROP_GPU_COPY = "DROP_GPU_COPY"
    DROP_CPU_COPY = "DROP_CPU_COPY"
    FINAL_RECLAIM = "FINAL_RECLAIM"


@dataclass(frozen=True)
class CleanupDecision:
    action: CleanupAction
    reason: str


class DuplicateCleanupPlanner:
    """Chooses duplicate cleanup without treating it as final reclaim."""

    def decide(
        self,
        record,
        *,
        gpu_pressure_high: bool = False,
        cpu_pressure_high: bool = False,
        gpu_protected: bool = False,
        combined_capacity_pressure: bool = False,
        semantic_dead: bool = False,
        cache_evictable: bool = False,
    ) -> CleanupDecision:
        if record.inflight_transfer_task_id is not None:
            return CleanupDecision(CleanupAction.KEEP, "inflight_copy")
        if semantic_dead:
            return CleanupDecision(CleanupAction.FINAL_RECLAIM, "semantic_dead")
        if record.state == ResidencyState.GPU_AND_CPU:
            if gpu_pressure_high and record.cpu_copy_valid:
                return CleanupDecision(CleanupAction.DROP_GPU_COPY, "gpu_pressure_duplicate_cleanup")
            if cpu_pressure_high and gpu_protected and record.gpu_copy_valid:
                return CleanupDecision(CleanupAction.DROP_CPU_COPY, "cpu_pressure_duplicate_cleanup")
            return CleanupDecision(CleanupAction.KEEP, "keep_duplicate")
        if cache_evictable and record.state == ResidencyState.CPU_ONLY and combined_capacity_pressure:
            return CleanupDecision(CleanupAction.FINAL_RECLAIM, "cache_evictable_combined_pressure")
        return CleanupDecision(CleanupAction.KEEP, "no_cleanup")


class ReclaimExecutor:
    """Executes reclaim and rebuild operations against StaticResidencyTable."""

    def __init__(self, residency_table: StaticResidencyTable) -> None:
        self.residency_table = residency_table

    def apply_cleanup(self, cache_block_key: CacheBlockKey, decision: CleanupDecision) -> None:
        if decision.action == CleanupAction.DROP_GPU_COPY:
            self.residency_table.drop_gpu_copy(cache_block_key)
        elif decision.action == CleanupAction.DROP_CPU_COPY:
            self.residency_table.drop_cpu_copy(cache_block_key)
        elif decision.action == CleanupAction.FINAL_RECLAIM:
            self.residency_table.final_reclaim(cache_block_key)

    def rebuild_by_prefill(self, bundle: KVBlockBundle, gpu_replica: ReplicaHandle):
        return self.residency_table.put_gpu_bundle(bundle, gpu_replica)
