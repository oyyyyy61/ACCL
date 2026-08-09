"""CPU-capacity and SSD-tier benchmark model."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from offload.benchmarks.dag_policy.admission import estimate_next_use_index
from offload.benchmarks.dag_policy.models import DAGNode


@dataclass
class SSDTierEntry:
    node_id: str
    blocks: int
    next_use_index: int | None
    last_access_index: int
    location: str = "cpu"
    ssd_path: str | None = None


@dataclass
class SSDTierStats:
    enabled: bool = False
    cpu_capacity_limited: bool = False
    cpu_capacity_blocks: int = 0
    cpu_peak_blocks: int = 0
    cpu_final_blocks: int = 0
    ssd_final_blocks: int = 0
    cpu_pressure_events: int = 0
    ssd_demote_events: int = 0
    ssd_demote_blocks: int = 0
    ssd_warmup_events: int = 0
    ssd_warmup_blocks: int = 0
    ssd_critical_restore_blocks: int = 0
    prefetch_admission_checks: int = 0
    prefetch_admitted: int = 0
    prefetch_requested_blocks: int = 0
    prefetch_admitted_blocks: int = 0
    prefetch_admitted_after_ssd_demote: int = 0
    prefetch_skipped_no_cpu_space: int = 0
    prefetch_cost_budget_blocks: int = 0
    prefetch_cost_capped_events: int = 0
    prefetch_skipped_cost_budget: int = 0
    prefetch_estimated_transfer_ms: float = 0.0
    prefetch_estimated_hidden_ms: float = 0.0
    prefetch_estimated_exposed_ms: float = 0.0
    prefetch_estimated_benefit_ms: float = 0.0
    prefetch_critical_budget_blocks: int = 0
    prefetch_critical_capped_events: int = 0
    ssd_write_ms: float = 0.0
    ssd_read_ms: float = 0.0
    ssd_critical_restore_ms: float = 0.0
    cpu_only_evicted_blocks: int = 0
    cpu_capacity_limited_miss_blocks: int = 0
    cpu_capacity_limited_recompute_ms: float = 0.0
    ssd_capacity_saved_blocks: int = 0
    ssd_capacity_benefit_ms: float = 0.0
    ssd_file_write_ms: float = 0.0
    ssd_file_read_ms: float = 0.0


class BenchmarkSSDTier:
    def __init__(
        self,
        *,
        args: argparse.Namespace,
        nodes: list[DAGNode],
        native_max_offload_tokens: int | None,
        enable_ssd: bool = True,
    ) -> None:
        derived_blocks = (
            max(1, math.ceil(native_max_offload_tokens / args.block_size))
            if native_max_offload_tokens is not None
            else max(1, args.sidecar_cpu_blocks)
        )
        configured_blocks = int(args.ssd_tier_cpu_blocks or derived_blocks)
        self.nodes = nodes
        self.cpu_capacity_blocks = max(1, configured_blocks)
        self.high_watermark = min(1.0, max(0.0, args.ssd_tier_high_watermark))
        self.low_watermark = min(
            self.high_watermark, max(0.0, args.ssd_tier_low_watermark)
        )
        self.reserve_blocks = max(0, int(args.ssd_tier_prefetch_reserve_blocks))
        self.demote_lead_nodes = max(0, int(args.ssd_tier_demote_lead_nodes))
        self.warmup_lead_nodes = max(0, int(args.ssd_tier_warmup_lead_nodes))
        self.write_ms_per_block = max(0.0, float(args.ssd_tier_write_ms_per_block))
        self.read_ms_per_block = max(0.0, float(args.ssd_tier_read_ms_per_block))
        self.enable_ssd = enable_ssd
        self.io_mode = getattr(args, "ssd_tier_io_mode", "analytic")
        default_io_bytes = getattr(args, "sidecar_block_bytes", 256)
        self.io_bytes_per_block = max(
            0,
            int(getattr(args, "ssd_tier_io_bytes_per_block", default_io_bytes)),
        )
        self.io_dir = Path(
            getattr(
                args,
                "ssd_tier_io_dir",
                "offload/experiments/results/ssd_tier_io",
            )
        )
        self._io_payload_cache: dict[int, bytes] = {}
        self.recompute_ms_per_block = max(
            0.0,
            float(
                getattr(args, "profiled_recompute_ms_per_block", None)
                or (
                    float(getattr(args, "ttl_cost_prefill_ms_per_token", 0.05))
                    * int(args.block_size)
                )
            ),
        )
        self.entries: list[SSDTierEntry] = []
        self.stats = SSDTierStats(
            enabled=enable_ssd,
            cpu_capacity_limited=True,
            cpu_capacity_blocks=self.cpu_capacity_blocks,
        )

    @property
    def cpu_blocks(self) -> int:
        return sum(entry.blocks for entry in self.entries if entry.location == "cpu")

    @property
    def ssd_blocks(self) -> int:
        return sum(entry.blocks for entry in self.entries if entry.location == "ssd")

    def before_node(self, node_index: int) -> None:
        self._warmup_due_entries(node_index)
        evicted_blocks = sum(
            entry.blocks
            for entry in self.entries
            if entry.location == "evicted" and entry.next_use_index == node_index
        )
        if evicted_blocks > 0:
            self.stats.cpu_capacity_limited_miss_blocks += evicted_blocks
            self.stats.cpu_capacity_limited_recompute_ms += (
                evicted_blocks * self.recompute_ms_per_block
            )
        critical_entries = [
            entry
            for entry in self.entries
            if entry.location == "ssd" and entry.next_use_index == node_index
        ]
        critical_blocks = sum(entry.blocks for entry in critical_entries)
        if not critical_entries:
            return
        self.stats.ssd_critical_restore_blocks += critical_blocks
        self.stats.ssd_critical_restore_ms += critical_blocks * self.read_ms_per_block
        self._record_capacity_benefit(critical_blocks)
        warmed = 0
        for entry in sorted(
            critical_entries,
            key=lambda item: (
                item.next_use_index is None,
                item.next_use_index if item.next_use_index is not None else 10**9,
            ),
        ):
            if self._free_blocks() < entry.blocks:
                self._demote_until_free(
                    node_index=node_index,
                    required_free=entry.blocks,
                    ignore_lead=True,
                )
            if self._free_blocks() >= entry.blocks:
                warmed += self._restore_entry(
                    entry,
                    node_index=node_index,
                    count_capacity_benefit=False,
                )
            else:
                self.stats.ssd_read_ms += entry.blocks * self.read_ms_per_block
                entry.last_access_index = node_index
        if warmed > 0:
            self.stats.ssd_warmup_events += 1
            self.stats.ssd_warmup_blocks += warmed
        self._enforce_capacity(node_index)

    def admit_prefetch(
        self,
        *,
        node_index: int,
        prefetch_blocks: int,
    ) -> int:
        self.stats.prefetch_admission_checks += 1
        prefetch_blocks = max(1, prefetch_blocks)
        self.stats.prefetch_requested_blocks += prefetch_blocks
        self._warmup_due_entries(node_index)
        required_free = min(
            self.cpu_capacity_blocks,
            prefetch_blocks + self.reserve_blocks,
        )
        demoted = 0
        prior_cpu_only_evicted_blocks = self.stats.cpu_only_evicted_blocks
        if not self._has_required_free(required_free):
            demoted = self._demote_until_free(
                node_index=node_index,
                required_free=required_free,
            )
        admitted_blocks = min(
            prefetch_blocks,
            max(0, self._free_blocks() - self.reserve_blocks),
        )
        if admitted_blocks <= 0:
            self.stats.prefetch_skipped_no_cpu_space += 1
            return 0
        self.stats.prefetch_admitted += 1
        self.stats.prefetch_admitted_blocks += admitted_blocks
        if demoted > 0 or prior_cpu_only_evicted_blocks > 0:
            self.stats.prefetch_admitted_after_ssd_demote += 1
        self._observe_transient_cpu_blocks(admitted_blocks)
        return admitted_blocks

    def observe_prefetch_cost_budget(
        self,
        *,
        admitted_blocks: int,
        budget_blocks: int,
        estimated_transfer_ms: float,
        estimated_hidden_ms: float,
        estimated_exposed_ms: float,
        estimated_benefit_ms: float,
    ) -> None:
        self.stats.prefetch_cost_budget_blocks += max(0, int(budget_blocks))
        if budget_blocks < admitted_blocks:
            self.stats.prefetch_cost_capped_events += 1
        if admitted_blocks > 0 and budget_blocks <= 0:
            self.stats.prefetch_skipped_cost_budget += 1
        self.stats.prefetch_estimated_transfer_ms += max(
            0.0,
            float(estimated_transfer_ms),
        )
        self.stats.prefetch_estimated_hidden_ms += max(
            0.0,
            float(estimated_hidden_ms),
        )
        self.stats.prefetch_estimated_exposed_ms += max(
            0.0,
            float(estimated_exposed_ms),
        )
        self.stats.prefetch_estimated_benefit_ms += max(
            0.0,
            float(estimated_benefit_ms),
        )

    def observe_prefetch_critical_budget(
        self,
        *,
        cost_budget_blocks: int,
        critical_budget_blocks: int,
    ) -> None:
        self.stats.prefetch_critical_budget_blocks += max(
            0,
            int(critical_budget_blocks),
        )
        if critical_budget_blocks < cost_budget_blocks:
            self.stats.prefetch_critical_capped_events += 1

    def observe_store(
        self,
        *,
        node: DAGNode,
        node_index: int,
        blocks: int,
    ) -> None:
        if blocks <= 0:
            return
        self.entries.append(
            SSDTierEntry(
                node_id=node.node_id,
                blocks=blocks,
                next_use_index=estimate_next_use_index(self.nodes, node_index),
                last_access_index=node_index,
            )
        )
        self._update_cpu_peak()
        if self.cpu_blocks > self.cpu_capacity_blocks * self.high_watermark:
            self.stats.cpu_pressure_events += 1
            target_free = max(
                0,
                self.cpu_capacity_blocks
                - int(self.cpu_capacity_blocks * self.low_watermark),
            )
            self._demote_until_free(
                node_index=node_index,
                required_free=target_free,
            )
        self._enforce_capacity(node_index)

    def summary(self) -> dict[str, Any]:
        self.stats.cpu_final_blocks = self.cpu_blocks
        self.stats.ssd_final_blocks = self.ssd_blocks
        result = asdict(self.stats)
        result["cpu_occupancy_ratio"] = round(
            self.cpu_blocks / self.cpu_capacity_blocks,
            4,
        )
        return result

    def _free_blocks(self) -> int:
        return max(0, self.cpu_capacity_blocks - self.cpu_blocks)

    def _has_required_free(self, required_free: int) -> bool:
        return self.cpu_blocks + max(0, required_free) <= self.cpu_capacity_blocks

    def _capacity_deficit(self, required_free: int) -> int:
        return max(
            0, self.cpu_blocks + max(0, required_free) - self.cpu_capacity_blocks
        )

    def _record_capacity_benefit(self, blocks: int) -> None:
        if blocks <= 0:
            return
        self.stats.ssd_capacity_saved_blocks += blocks
        self.stats.ssd_capacity_benefit_ms += blocks * self.recompute_ms_per_block

    def _observe_transient_cpu_blocks(self, blocks: int) -> None:
        self.stats.cpu_peak_blocks = max(
            self.stats.cpu_peak_blocks,
            self.cpu_blocks + blocks,
        )

    def _update_cpu_peak(self) -> None:
        self.stats.cpu_peak_blocks = max(self.stats.cpu_peak_blocks, self.cpu_blocks)

    def _warmup_due_entries(
        self,
        node_index: int,
        *,
        force_due: bool = False,
    ) -> int:
        warmed = 0
        for entry in sorted(
            self.entries,
            key=lambda item: (
                item.next_use_index is None,
                item.next_use_index if item.next_use_index is not None else 10**9,
            ),
        ):
            if entry.location != "ssd":
                continue
            due = (
                entry.next_use_index is not None
                and entry.next_use_index <= node_index + self.warmup_lead_nodes
            )
            if not due and not force_due:
                continue
            if self._free_blocks() < entry.blocks:
                self._demote_until_free(
                    node_index=node_index,
                    required_free=entry.blocks,
                )
            if self._free_blocks() < entry.blocks and not force_due:
                continue
            if self._free_blocks() < entry.blocks:
                continue
            warmed += self._restore_entry(
                entry,
                node_index=node_index,
                count_capacity_benefit=True,
            )
        if warmed > 0:
            self.stats.ssd_warmup_events += 1
            self.stats.ssd_warmup_blocks += warmed
        self._enforce_capacity(node_index)
        return warmed

    def _restore_entry(
        self,
        entry: SSDTierEntry,
        *,
        node_index: int,
        count_capacity_benefit: bool,
    ) -> int:
        self._read_entry_from_ssd(entry)
        entry.location = "cpu"
        entry.last_access_index = node_index
        self.stats.ssd_read_ms += entry.blocks * self.read_ms_per_block
        if count_capacity_benefit:
            self._record_capacity_benefit(entry.blocks)
        self._update_cpu_peak()
        return entry.blocks

    def _demote_until_free(
        self,
        *,
        node_index: int,
        required_free: int,
        ignore_lead: bool = False,
    ) -> int:
        demoted = 0
        while self._capacity_deficit(required_free) > 0:
            candidate = self._select_demote_candidate(
                node_index,
                ignore_lead=ignore_lead,
            )
            if candidate is None:
                break
            if self.enable_ssd:
                candidate.location = "ssd"
                self._write_entry_to_ssd(candidate)
            else:
                candidate.location = "evicted"
            candidate.last_access_index = node_index
            demoted += candidate.blocks
        if demoted > 0:
            self.stats.ssd_demote_events += 1
            self.stats.ssd_demote_blocks += demoted
            self.stats.cpu_only_evicted_blocks += demoted
            if self.enable_ssd:
                self.stats.ssd_write_ms += demoted * self.write_ms_per_block
        return demoted

    def _enforce_capacity(self, node_index: int) -> int:
        if self.cpu_blocks <= self.cpu_capacity_blocks:
            return 0
        return self._demote_until_free(
            node_index=node_index,
            required_free=0,
            ignore_lead=True,
        )

    def _select_demote_candidate(
        self,
        node_index: int,
        *,
        ignore_lead: bool = False,
    ) -> SSDTierEntry | None:
        candidates: list[SSDTierEntry] = []
        for entry in self.entries:
            if entry.location != "cpu":
                continue
            if entry.next_use_index is None:
                candidates.append(entry)
                continue
            if (
                ignore_lead
                or entry.next_use_index - node_index >= self.demote_lead_nodes
            ):
                candidates.append(entry)
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda entry: (
                entry.next_use_index is None,
                entry.next_use_index if entry.next_use_index is not None else 10**9,
                -entry.last_access_index,
            ),
        )

    def _entry_path(self, entry: SSDTierEntry) -> Path:
        digest = hashlib.sha256(
            f"{entry.node_id}:{entry.last_access_index}:{entry.blocks}".encode()
        ).hexdigest()[:16]
        return self.io_dir / f"{entry.node_id}_{digest}.kv"

    def _payload_for_blocks(self, blocks: int) -> bytes:
        size = blocks * self.io_bytes_per_block
        if size <= 0:
            return b""
        cached = self._io_payload_cache.get(size)
        if cached is not None:
            return cached
        seed = hashlib.sha256(f"ssd-tier:{size}".encode()).digest()
        payload = (seed * math.ceil(size / len(seed)))[:size]
        self._io_payload_cache[size] = payload
        return payload

    def _write_entry_to_ssd(self, entry: SSDTierEntry) -> None:
        if self.io_mode != "file" or self.io_bytes_per_block <= 0:
            return
        self.io_dir.mkdir(parents=True, exist_ok=True)
        path = self._entry_path(entry)
        started = time.perf_counter()
        path.write_bytes(self._payload_for_blocks(entry.blocks))
        self.stats.ssd_file_write_ms += (time.perf_counter() - started) * 1000
        entry.ssd_path = str(path)

    def _read_entry_from_ssd(self, entry: SSDTierEntry) -> None:
        if self.io_mode != "file" or not entry.ssd_path:
            return
        path = Path(entry.ssd_path)
        if not path.exists():
            return
        started = time.perf_counter()
        _ = path.read_bytes()
        self.stats.ssd_file_read_ms += (time.perf_counter() - started) * 1000
