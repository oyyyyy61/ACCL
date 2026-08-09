# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from collections import OrderedDict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from typing import Literal

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    LookupResult,
    OffloadAllocationRecord,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    ReqContextSnapshot,
    RequestOffloadingContext,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    CPUOffloadingMetrics,
    append_cpu_allocation_open_events,
    append_cpu_allocation_removal_events,
    append_cpu_request_binding_open,
    append_cpu_request_binding_release,
    cpu_lifecycle_identity,
)
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

_CACHE_POLICIES: dict[str, type[CachePolicy]] = {
    "lru": LRUCachePolicy,
    "arc": ARCCachePolicy,
}


@dataclass(frozen=True, slots=True)
class _CPURequestBinding:
    allocation: OffloadAllocationRecord
    owner: ReqContextSnapshot
    binding_id: str
    bind_event_id: str


class CPUOffloadingManager(OffloadingManager):
    """
    An OffloadingManager with a pluggable CachePolicy (LRU or ARC).

    The manager owns all shared logic: ref-counting, event emission,
    block pool management, and the prepare_store/complete_store skeletons.
    Policy-specific block organization and eviction decisions are delegated
    to the CachePolicy implementation.
    """

    def __init__(
        self,
        num_blocks: int,
        cache_policy: Literal["lru", "arc"] = "lru",
        enable_events: bool = False,
        store_threshold: int = 1,
        max_tracker_size: int = 64_000,
        payload_bytes_by_group: tuple[int, ...] | None = None,
        allocated_bytes_per_slot: int | None = None,
    ):
        if (payload_bytes_by_group is None) != (allocated_bytes_per_slot is None):
            raise ValueError(
                "payload_bytes_by_group and allocated_bytes_per_slot must be "
                "provided together"
            )
        if payload_bytes_by_group is not None and allocated_bytes_per_slot is not None:
            if allocated_bytes_per_slot < 0:
                raise ValueError("allocated_bytes_per_slot must be non-negative")
            if any(num_bytes < 0 for num_bytes in payload_bytes_by_group):
                raise ValueError("payload bytes must be non-negative")
            if any(
                num_bytes > allocated_bytes_per_slot
                for num_bytes in payload_bytes_by_group
            ):
                raise ValueError("payload bytes cannot exceed allocated slot bytes")

        self.medium: str = CPULoadStoreSpec.medium()
        self._num_blocks: int = num_blocks
        self._num_allocated_blocks: int = 0
        self._free_list: list[int] = []
        self._slot_generations: list[int] = [0] * num_blocks
        self._allocations: dict[OffloadKey, OffloadAllocationRecord] = {}
        self._active_load_bindings: dict[
            tuple[OffloadKey, ReqContextSnapshot], list[_CPURequestBinding]
        ] = {}
        self._load_binding_sequence = 0
        self._payload_bytes_by_group = payload_bytes_by_group
        self._allocated_bytes_per_slot = allocated_bytes_per_slot
        self.events: list[OffloadingEvent] | None = [] if enable_events else None
        policy_cls = _CACHE_POLICIES.get(cache_policy)
        if policy_cls is None:
            raise ValueError(
                f"Unknown cache policy: {cache_policy!r}. "
                f"Supported: {list(_CACHE_POLICIES)}"
            )
        self._policy: CachePolicy = policy_cls(cache_capacity=num_blocks)
        # Track the number of blocks in the cache that are evictable. i.e. ref_cnt 0.
        self._num_evictable_cache_blocks: int = 0

        self.store_threshold: int = store_threshold
        self.max_tracker_size: int = max_tracker_size
        self.stores_skipped_in_current_batch: int = 0

        # Number of block references. It is ordered so can evict the LRU entry in O(1).
        self.counts: OrderedDict[OffloadKey, int] | None = (
            OrderedDict() if store_threshold >= 2 else None
        )

    # --- block pool ---

    def _get_num_free_blocks(self) -> int:
        return len(self._free_list) + self._num_blocks - self._num_allocated_blocks

    def _allocate_blocks(self, keys: list[OffloadKey]) -> list[BlockStatus]:
        num_fresh = min(len(keys), self._num_blocks - self._num_allocated_blocks)
        num_reused = len(keys) - num_fresh
        assert len(self._free_list) >= num_reused

        # allocate fresh blocks
        blocks: list[BlockStatus] = []
        for _ in range(num_fresh):
            blocks.append(BlockStatus(self._num_allocated_blocks))
            self._num_allocated_blocks += 1

        # allocate reused blocks
        for _ in range(num_reused):
            blocks.append(BlockStatus(self._free_list.pop()))
        return blocks

    def _free_block(self, block: BlockStatus) -> None:
        self._free_list.append(block.block_id)

    @staticmethod
    def _snapshot_req_context(req_context: ReqContext) -> ReqContextSnapshot:
        params = req_context.kv_transfer_params or {}

        def optional_str(key: str) -> str | None:
            value = params.get(key)
            return value if isinstance(value, str) and value else None

        return ReqContextSnapshot(
            req_id=req_context.req_id,
            trace_file=optional_str("offload_trace_file"),
            trace_id=optional_str("offload_trace_id"),
            run_id=optional_str("offload_run_id"),
            phase=optional_str("offload_phase"),
            workflow_id=optional_str("offload_workflow_id"),
            lifecycle_accounting=(params.get("offload_lifecycle_accounting") is True),
        )

    def _validated_req_snapshot(
        self, req_context: ReqContext
    ) -> ReqContextSnapshot | None:
        if self.events is None:
            params = req_context.kv_transfer_params or {}
            if params.get("offload_lifecycle_accounting") is True:
                raise RuntimeError(
                    "strict CPU lifecycle accounting requires manager event capture"
                )
            return None

        snapshot = self._snapshot_req_context(req_context)
        if snapshot.lifecycle_accounting:
            cpu_lifecycle_identity(snapshot)
            if self._payload_bytes_by_group is None:
                raise ValueError(
                    "strict CPU lifecycle accounting requires payload byte metadata"
                )
            if (
                type(self._allocated_bytes_per_slot) is not int
                or self._allocated_bytes_per_slot <= 0
            ):
                raise ValueError(
                    "strict CPU lifecycle accounting requires positive allocated bytes"
                )
        return snapshot

    def _payload_bytes(self, key: OffloadKey) -> tuple[int, int | None]:
        group_idx = get_offload_group_idx(key)
        if self._payload_bytes_by_group is None:
            return group_idx, None
        if group_idx >= len(self._payload_bytes_by_group):
            raise ValueError(f"offload key has unknown group index {group_idx}")
        return group_idx, self._payload_bytes_by_group[group_idx]

    def _record_allocations(
        self,
        keys: list[OffloadKey],
        blocks: list[BlockStatus],
        producer: ReqContextSnapshot | None,
    ) -> None:
        records: list[OffloadAllocationRecord] = []
        for key, block in zip(keys, blocks):
            group_idx, payload_bytes = self._payload_bytes(key)
            slot = block.block_id
            self._slot_generations[slot] += 1
            if producer is None:
                continue
            generation = self._slot_generations[slot]
            canonical: dict[str, str | None] = {
                "content_handle": None,
                "allocate_event_id": None,
                "mapping_id": None,
                "map_event_id": None,
                "request_binding_id": None,
                "request_bind_event_id": None,
            }
            if producer.lifecycle_accounting:
                identity = cpu_lifecycle_identity(producer)
                content_handle = bytes(key).hex()
                allocation_base = (
                    f"cpu:{identity.trace_id}:{identity.run_id}:{identity.phase}:"
                    f"slot:{slot}:generation:{generation}"
                )
                binding_base = (
                    f"{allocation_base}:request:{identity.workflow_id}:"
                    f"{identity.request_id}:producer"
                )
                canonical = {
                    "content_handle": content_handle,
                    "allocate_event_id": f"{allocation_base}:allocate:completed",
                    "mapping_id": f"{allocation_base}:mapping:{content_handle}",
                    "map_event_id": f"{allocation_base}:map:completed",
                    "request_binding_id": binding_base,
                    "request_bind_event_id": f"{binding_base}:bind:completed",
                }
            record = OffloadAllocationRecord(
                key=key,
                physical_slot=slot,
                allocation_generation=generation,
                group_idx=group_idx,
                payload_bytes=payload_bytes,
                allocated_bytes=self._allocated_bytes_per_slot,
                producer=producer,
                **canonical,
            )
            self._allocations[key] = record
            records.append(record)
        append_cpu_allocation_open_events(records)

    def _emit_removal_event(
        self,
        records: list[OffloadAllocationRecord],
        *,
        reason: str,
        trigger_owner: ReqContextSnapshot | None,
    ) -> None:
        if records and self.events is not None:
            event = OffloadingEvent(
                keys=[record.key for record in records],
                medium=self.medium,
                removed=True,
                allocation_records=tuple(records),
                reason=reason,
                trigger_owner=trigger_owner,
                timestamp_ns=time.monotonic_ns(),
            )
            append_cpu_allocation_removal_events(event)
            event.lifecycle_accounted = True
            self.events.append(event)

    def _get_load_store_spec(
        self,
        keys: Iterable[OffloadKey],
        blocks: Iterable[BlockStatus],
    ) -> CPULoadStoreSpec:
        keys = list(keys)
        blocks = list(blocks)
        allocation_records = (
            tuple(self._allocations[key] for key in keys)
            if self.events is not None
            else ()
        )
        return CPULoadStoreSpec(
            [block.block_id for block in blocks],
            allocation_records,
        )

    def _prepare_load_bindings(
        self,
        keys: tuple[OffloadKey, ...],
        owner: ReqContextSnapshot | None,
    ) -> list[_CPURequestBinding]:
        if self.events is None:
            return []
        assert owner is not None
        bindings: list[_CPURequestBinding] = []
        for key in keys:
            allocation = self._allocations[key]
            allocation_is_strict = allocation.producer.lifecycle_accounting
            if allocation_is_strict != owner.lifecycle_accounting:
                raise ValueError(
                    "CPU loads cannot mix strict and legacy lifecycle ownership"
                )
            if not allocation_is_strict:
                continue
            self._load_binding_sequence += 1
            assert allocation.allocate_event_id is not None
            owner_identity = cpu_lifecycle_identity(owner)
            binding_id = (
                f"{allocation.allocate_event_id}:request:"
                f"{owner_identity.workflow_id}:{owner_identity.request_id}:"
                f"load:{self._load_binding_sequence}"
            )
            bindings.append(
                _CPURequestBinding(
                    allocation=allocation,
                    owner=owner,
                    binding_id=binding_id,
                    bind_event_id=f"{binding_id}:bind:completed",
                )
            )
        return bindings

    @staticmethod
    def _append_load_binding_opens(bindings: list[_CPURequestBinding]) -> None:
        for binding in bindings:
            append_cpu_request_binding_open(
                binding.allocation,
                binding.owner,
                binding_id=binding.binding_id,
                bind_event_id=binding.bind_event_id,
            )

    @staticmethod
    def _append_load_binding_releases(
        bindings: Iterable[_CPURequestBinding],
        *,
        reason: str,
    ) -> None:
        for binding in bindings:
            append_cpu_request_binding_release(
                binding.allocation,
                binding.owner,
                binding_id=binding.binding_id,
                bind_event_id=binding.bind_event_id,
                reason=reason,
            )

    def _active_bindings_for_completion(
        self,
        keys: tuple[OffloadKey, ...],
        owner: ReqContextSnapshot | None,
    ) -> list[_CPURequestBinding]:
        if self.events is None:
            return []
        assert owner is not None
        bindings: list[_CPURequestBinding] = []
        for key in keys:
            allocation = self._allocations[key]
            allocation_is_strict = allocation.producer.lifecycle_accounting
            if allocation_is_strict != owner.lifecycle_accounting:
                raise ValueError(
                    "CPU loads cannot mix strict and legacy lifecycle ownership"
                )
            if not allocation_is_strict:
                continue
            active = self._active_load_bindings.get((key, owner))
            if not active:
                raise RuntimeError(
                    "strict CPU load completion has no live request binding"
                )
            bindings.append(active[0])
        return bindings

    def _forget_load_bindings(self, bindings: Iterable[_CPURequestBinding]) -> None:
        for binding in bindings:
            active_key = (binding.allocation.key, binding.owner)
            active = self._active_load_bindings[active_key]
            if active[0] != binding:
                raise RuntimeError("strict CPU load binding completion is out of order")
            active.pop(0)
            if not active:
                del self._active_load_bindings[active_key]

    # --- OffloadingManager interface ---

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        producer = self._validated_req_snapshot(req_context)
        if producer is None or not producer.lifecycle_accounting:
            return

        for key, record in tuple(self._allocations.items()):
            if record.producer != producer or record.producer_binding_released:
                continue
            assert record.request_binding_id is not None
            assert record.request_bind_event_id is not None
            append_cpu_request_binding_release(
                record,
                producer,
                binding_id=record.request_binding_id,
                bind_event_id=record.request_bind_event_id,
                reason="request_finished",
            )
            self._allocations[key] = replace(
                record,
                producer_binding_released=True,
            )

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if self.counts is not None:
            if key in self.counts:
                self.counts.move_to_end(key)
                self.counts[key] += 1
            else:
                if len(self.counts) >= self.max_tracker_size:
                    self.counts.popitem(last=False)
                self.counts[key] = 1
        block = self._policy.get(key)
        if block is None:
            return LookupResult.MISS
        if not block.is_ready:
            return LookupResult.HIT_PENDING
        return LookupResult.HIT

    @override
    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        owner = self._validated_req_snapshot(req_context)
        ordered_keys = tuple(keys)
        if len(set(ordered_keys)) != len(ordered_keys) and (
            owner is not None and owner.lifecycle_accounting
        ):
            raise ValueError("strict CPU load keys must be unique")

        blocks: list[BlockStatus] = []
        for key in ordered_keys:
            block = self._policy.get(key)
            assert block is not None, f"Block {key!r} not found in cache"
            assert block.is_ready, f"Block {key!r} is not ready for reading"
            if self.events is not None and key not in self._allocations:
                raise RuntimeError("CPU allocation ledger is missing a load key")
            blocks.append(block)

        bindings = self._prepare_load_bindings(ordered_keys, owner)
        self._append_load_binding_opens(bindings)
        for binding in bindings:
            self._active_load_bindings.setdefault(
                (binding.allocation.key, binding.owner), []
            ).append(binding)

        for key, block in zip(ordered_keys, blocks):
            if block.ref_cnt == 0:
                self._policy.mark_non_evictable(key)
                self._num_evictable_cache_blocks -= 1  # ref_cnt 0 -> 1
                assert self._num_evictable_cache_blocks >= 0
            block.ref_cnt += 1
        return self._get_load_store_spec(ordered_keys, blocks)

    @override
    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        self._policy.touch(keys)

    @override
    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        owner = self._validated_req_snapshot(req_context)
        ordered_keys = tuple(keys)
        if len(set(ordered_keys)) != len(ordered_keys) and (
            owner is not None and owner.lifecycle_accounting
        ):
            raise ValueError("strict CPU load completion keys must be unique")

        blocks: list[BlockStatus] = []
        for key in ordered_keys:
            block = self._policy.get(key)
            assert block is not None, f"Block {key!r} not found"
            assert block.ref_cnt > 0, f"Block {key!r} ref_cnt is already 0"
            if self.events is not None and key not in self._allocations:
                raise RuntimeError("CPU allocation ledger is missing a load key")
            blocks.append(block)

        bindings = self._active_bindings_for_completion(ordered_keys, owner)
        self._append_load_binding_releases(bindings, reason="load_detach")
        self._forget_load_bindings(bindings)

        for key, block in zip(ordered_keys, blocks):
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                self._num_evictable_cache_blocks += 1  # ref_cnt 1 -> 0
                self._policy.mark_evictable(key)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        producer = self._validated_req_snapshot(req_context)
        if self.counts is not None:
            num_keys = len(keys)
            keys = [k for k in keys if self.counts.get(k, 0) >= self.store_threshold]
            self.stores_skipped_in_current_batch += num_keys - len(keys)
        # One content key maps to one physical slot. Keep the caller's order
        # while preventing duplicate input from leaking overwritten slots.
        keys = list(dict.fromkeys(keys))
        # filter out blocks that are already stored
        keys_to_store = [k for k in keys if self._policy.get(k) is None]

        # Validate group byte metadata before eviction mutates policy state.
        for key in keys_to_store:
            _, payload_bytes = self._payload_bytes(key)
            if (
                producer is not None
                and producer.lifecycle_accounting
                and (type(payload_bytes) is not int or payload_bytes <= 0)
            ):
                raise ValueError(
                    "strict CPU lifecycle accounting requires positive payload bytes"
                )

        if not keys_to_store:
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=self._get_load_store_spec([], []),
                evicted_keys=[],
            )

        num_blocks_to_evict = len(keys_to_store) - self._get_num_free_blocks()

        to_evict: list[OffloadKey] = []
        if num_blocks_to_evict > 0:
            if num_blocks_to_evict > self._num_evictable_cache_blocks:
                # Eviction will fail.
                return None
            # There is a still a chance for eviction failure as some of the
            # idle blocks might be in the protected list.

            # Blocks from the original input are excluded from eviction candidates:
            # a block that was already stored must remain in the cache after this call.
            protected = set(keys)
            evicted = self._policy.evict(num_blocks_to_evict, protected)
            if evicted is None:
                return None

            # cache-policy removes only idle blocks.
            self._num_evictable_cache_blocks -= len(evicted)
            assert self._num_evictable_cache_blocks >= 0

            eviction_records = (
                [self._allocations[key] for key, _ in evicted]
                if self.events is not None
                else []
            )
            self._emit_removal_event(
                eviction_records,
                reason="capacity",
                trigger_owner=producer,
            )
            for key, block in evicted:
                if self.events is not None:
                    record = self._allocations.pop(key)
                    assert record.physical_slot == block.block_id
                self._free_block(block)
                to_evict.append(key)

        blocks = self._allocate_blocks(keys_to_store)
        assert len(blocks) == len(keys_to_store), (
            "Block pool did not allocate the expected number of blocks"
        )

        for key, block in zip(keys_to_store, blocks):
            self._policy.insert(key, block)
        self._record_allocations(keys_to_store, blocks, producer)

        # build store specs for allocated blocks
        store_spec = self._get_load_store_spec(keys_to_store, blocks)

        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=store_spec,
            evicted_keys=to_evict,
        )

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        keys = tuple(dict.fromkeys(keys))
        stored_keys: list[OffloadKey] = []
        trigger_owner = self._validated_req_snapshot(req_context)

        if success:
            for key in keys:
                block = self._policy.get(key)
                if block is not None and not block.is_ready:
                    block.ref_cnt = 0
                    self._num_evictable_cache_blocks += 1
                    self._policy.mark_evictable(key)
                    stored_keys.append(key)
        else:
            failed_records: list[OffloadAllocationRecord] = []
            failed_blocks: list[tuple[OffloadKey, BlockStatus]] = []
            for key in keys:
                block = self._policy.get(key)
                if block is not None and not block.is_ready:
                    failed_blocks.append((key, block))
                    if self.events is not None:
                        failed_records.append(self._allocations[key])

            self._emit_removal_event(
                failed_records,
                reason="failed_store_cleanup",
                trigger_owner=trigger_owner,
            )
            for key, block in failed_blocks:
                self._policy.remove(key)
                if self.events is not None:
                    self._allocations.pop(key)
                self._free_block(block)

        if stored_keys and self.events is not None:
            records = tuple(self._allocations[key] for key in stored_keys)
            self.events.append(
                OffloadingEvent(
                    keys=stored_keys,
                    medium=self.medium,
                    removed=False,
                    allocation_records=records,
                    reason="store_complete",
                    trigger_owner=trigger_owner,
                    timestamp_ns=time.monotonic_ns(),
                )
            )

    @override
    def reset_cache(self) -> None:
        # Clear ALL blocks unconditionally. The scheduler's _stale_job_threshold
        # guarantees that complete_load / complete_store are never called for
        # pre-reset jobs, so no lazy cleanup is needed. The scheduler also
        # flushes in-flight load job IDs to the workers before any new stores
        # can begin, preventing a cross-direction data race on reused offload block IDs.
        active_bindings = [
            binding
            for bindings in self._active_load_bindings.values()
            for binding in bindings
        ]
        self._append_load_binding_releases(active_bindings, reason="reset")
        self._active_load_bindings.clear()

        reset_records = list(self._allocations.values())
        self._emit_removal_event(
            reset_records,
            reason="reset",
            trigger_owner=None,
        )
        self._policy.clear()
        self._allocations.clear()
        self._num_evictable_cache_blocks = 0

        self._free_list.clear()
        self._num_allocated_blocks = 0

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = OffloadingConnectorStats()

        # Compute cache usage.
        num_used = (
            self._num_allocated_blocks
            - len(self._free_list)
            - self._num_evictable_cache_blocks
        )
        usage = num_used / self._num_blocks if self._num_blocks > 0 else 0.0
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC, usage)
        num_occupied = self._num_allocated_blocks - len(self._free_list)
        occupancy = num_occupied / self._num_blocks if self._num_blocks > 0 else 0.0
        stats.set_gauge(
            CPUOffloadingMetrics.CPU_CACHE_OCCUPANCY_PERC,
            occupancy,
        )

        if self.store_threshold >= 2:
            stats.increase_counter(
                CPUOffloadingMetrics.STORES_SKIPPED,
                self.stores_skipped_in_current_batch,
            )
            self.stores_skipped_in_current_batch = 0
        return stats
