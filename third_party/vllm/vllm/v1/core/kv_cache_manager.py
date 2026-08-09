# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

from vllm.distributed.kv_events import BlockStored, KVCacheEvent
from vllm.logger import init_logger
from vllm.v1.core.block_pool import (
    GPUAllocationBinding,
    GPULifecycleRecord,
    TTLOwnerSnapshot,
)
from vllm.v1.core.kv_cache_coordinator import (
    UnitaryKVCacheCoordinator,
    get_kv_cache_coordinator,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    get_kv_cache_spec_kind,
    get_kv_cache_spec_sliding_window,
)
from vllm.v1.kv_offload.lifecycle import (
    LifecycleBlockRef,
    append_lifecycle_event,
    lifecycle_identity_from_params,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


@dataclass
class KVCacheBlocks:
    """
    The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    `blocks[i][j]` refers to the i-th kv_cache_group
    and the j-th block of tokens.We don't use block of
    tokens as the outer dimension because it assumes all
    kv_cache_groups have the same number of blocks, which is true for now but
    will be broken if we want to give different block_size to different
    kv_cache_groups in the future.

    Each single type KVCacheBlocks could be represented as:
    - list[KVCacheBlock] for more than one KVCacheBlock
    - an empty tuple for requests without KVCacheBlock
      (a precomputed KVCacheBlocks is in KVCacheManager to avoid GC overhead)
    """

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """Adds two KVCacheBlocks instances."""
        return KVCacheBlocks(
            tuple(
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
    ) -> tuple[list[int], ...] | None:
        """
        Converts the KVCacheBlocks instance to block_ids.

        Returns:
            tuple[list[int], ...]: A tuple of lists where:
                - the outer tuple corresponds to KV cache groups
                - each inner list contains the block_ids of the blocks in that
                  group
        """
        if allow_none and all(len(group) == 0 for group in self.blocks):
            return None
        return tuple([blk.block_id for blk in group] for group in self.blocks)

    def get_unhashed_block_ids(self) -> list[int]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        # Skip padding blocks.
        return [
            [
                block.block_id
                for block in group
                if block.block_hash is None and not block.is_null
            ]
            for group in self.blocks
        ]

    def new_empty(self) -> "KVCacheBlocks":
        """
        Creates a new KVCacheBlocks instance with no blocks.
        """
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


@dataclass(frozen=True, slots=True)
class HardKVAdmissionCounterfactual:
    """Pure KV-admission result for releasing an exact hard-lease set."""

    lease_ids: tuple[str, ...]
    candidate_request_id: str
    decision_time: float
    referenced_blocks: int
    marginal_reclaimable_blocks: int
    candidate_overlap_blocks: int
    effective_capacity_gain: int
    prefix_hit_blocks: int
    evictable_prefix_hit_blocks_now: int
    evictable_prefix_hit_blocks_after: int
    free_blocks_now: int
    free_blocks_after: int
    watermark_blocks: int
    reserved_blocks: int
    full_gate_enabled: bool
    full_required_blocks_now: int | None
    full_required_blocks_after: int | None
    full_available_blocks_now: int | None
    full_available_blocks_after: int | None
    full_feasible_now: bool
    full_feasible_after: bool
    step_required_blocks_now: int
    step_required_blocks_after: int
    step_available_blocks_now: int
    step_available_blocks_after: int
    step_feasible_now: bool
    step_feasible_after: bool
    feasible_now: bool
    feasible_after: bool
    kv_admission_flip: bool
    blocking_gates_now: tuple[str, ...]
    blocking_gates_after: tuple[str, ...]


class KVCacheManager:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        max_num_batched_tokens: int | None = None,
        enable_caching: bool = True,
        use_eagle: bool = False,
        log_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
        watermark: float = 0.0,
        enable_gpu_lifecycle_records: bool = False,
    ) -> None:
        self.max_model_len = max_model_len
        # When unset, fall back to `max_model_len` so the recycling-aware cap
        # collapses to the prior (uncapped) admission behavior. The scheduler
        # always supplies the real value at runtime.
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max_model_len

        self.enable_caching = enable_caching
        self.use_eagle = use_eagle
        self.log_stats = log_stats
        self.metrics_collector = metrics_collector
        # FIXME: make prefix cache stats conditional on log_stats. We still need
        # this comment because when the log stats is enabled there are still
        # potential configs we could expose in the future.
        self.prefix_cache_stats = PrefixCacheStats() if log_stats else None

        self.coordinator = get_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            use_eagle=self.use_eagle,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
            enable_gpu_lifecycle_records=enable_gpu_lifecycle_records,
        )
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        self.kv_cache_config = kv_cache_config
        self._gpu_group_page_sizes = (
            tuple(
                group.kv_cache_spec.page_size_bytes
                for group in kv_cache_config.kv_cache_groups
            )
            if enable_gpu_lifecycle_records
            else ()
        )

        # Watermark: minimum number of KV cache blocks to keep free when
        # admitting waiting/preempted requests, to avoid frequent preemptions.
        assert watermark >= 0.0, "watermark must be non-negative"
        self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_spec_kind(group.kv_cache_spec).value,
                get_kv_cache_spec_sliding_window(group.kv_cache_spec),
            )
            for group in kv_cache_config.kv_cache_groups
        )

        # Pre-constructed KVCacheBlocks with no blocks, callers should use this
        # via create_kv_cache_blocks instead of creating new ones to avoid GC
        # overhead.
        #
        # We use nested tuples to ensure the empty KVCacheBlocks is immutable.
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

    @property
    def usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).
        """
        return self.block_pool.get_usage()

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        """Get (and reset) the prefix cache stats.

        Returns:
            The current prefix caching stats, or None if logging is disabled.
        """
        if not self.log_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.

        Args:
            request: The request to get the computed blocks.

        Returns:
            A tuple containing:
                - A list of blocks that are computed for the request.
                - The number of computed tokens.
        """
        # We skip finding the prefix cache hit when prefix caching is
        # disabled or the request is marked as skipping kv cache read
        # (which happens when the request requires prompt logprobs
        # or calls a pooling model with all pooling).
        if not self.enable_caching or request.skip_reading_prefix_cache:
            return self.empty_kv_cache_blocks, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        max_cache_hit_length = request.num_tokens - 1
        computed_blocks, num_new_computed_tokens = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )

        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.record(
                num_tokens=request.num_tokens,
                num_hits=num_new_computed_tokens,
                preempted=request.num_preemptions > 0,
            )

        return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens

    def get_hard_kv_admission_counterfactual(
        self,
        request: Request,
        lease_ids: Sequence[str],
        *,
        frozen_new_computed_blocks: KVCacheBlocks,
        num_new_local_computed_tokens: int,
        num_new_tokens: int,
        num_lookahead_tokens: int,
        full_sequence_must_fit: bool,
        reserved_blocks: int,
        has_scheduled_reqs: bool,
        decision_time: float,
    ) -> HardKVAdmissionCounterfactual:
        """Evaluate exact hard-lease release without mutating allocator state.

        This first version intentionally covers only a fresh waiting request in
        a unitary native FullAttention cache. The caller supplies a frozen
        prefix-hit list from the scheduling decision being audited.
        """

        coordinator = self.coordinator
        if type(coordinator) is not UnitaryKVCacheCoordinator:
            raise RuntimeError("hard admission query requires a unitary coordinator")
        if self.num_kv_cache_groups != 1 or len(coordinator.single_type_managers) != 1:
            raise RuntimeError("hard admission query requires exactly one cache group")
        manager = coordinator.single_type_managers[0]
        if (
            type(coordinator.kv_cache_spec) is not FullAttentionSpec
            or type(manager) is not FullAttentionManager
        ):
            raise RuntimeError(
                "hard admission query requires native FullAttention only"
            )
        if coordinator.dcp_world_size != 1 or coordinator.pcp_world_size != 1:
            raise RuntimeError("hard admission query excludes context parallelism")
        if self.use_eagle or manager.use_eagle:
            raise RuntimeError("hard admission query excludes speculative decoding")
        if not self.enable_caching or getattr(
            request, "skip_reading_prefix_cache", False
        ):
            raise RuntimeError("hard admission query requires prefix caching")
        if request.status != RequestStatus.WAITING:
            raise RuntimeError("hard admission query requires a waiting request")
        if request.num_computed_tokens != 0 or getattr(request, "num_preemptions", 0):
            raise RuntimeError("hard admission query requires first admission")
        if getattr(request, "stream_prefill", False) or getattr(
            request, "resumable", False
        ):
            raise RuntimeError("hard admission query excludes stream and resume")
        has_encoder_inputs = getattr(request, "has_encoder_inputs", False)
        if callable(has_encoder_inputs):
            has_encoder_inputs = has_encoder_inputs()
        if has_encoder_inputs or getattr(request, "mm_features", None):
            raise RuntimeError("hard admission query excludes encoder and multimodal")
        if request.request_id in manager.req_to_blocks or request.request_id in (
            manager.num_cached_block
        ):
            raise RuntimeError("hard admission query requires an empty block table")
        if isinstance(lease_ids, (str, bytes)):
            raise TypeError("lease_ids must be a sequence of exact handles")
        if (
            not isinstance(frozen_new_computed_blocks, KVCacheBlocks)
            or len(frozen_new_computed_blocks.blocks) != 1
        ):
            raise ValueError("hard admission query requires one frozen hit group")
        if (
            isinstance(num_new_local_computed_tokens, bool)
            or not isinstance(num_new_local_computed_tokens, int)
            or num_new_local_computed_tokens < 0
        ):
            raise ValueError("num_new_local_computed_tokens must be non-negative")
        if (
            isinstance(num_new_tokens, bool)
            or not isinstance(num_new_tokens, int)
            or num_new_tokens <= 0
        ):
            raise ValueError("num_new_tokens must be positive")
        if num_lookahead_tokens != 0:
            raise RuntimeError("hard admission query excludes lookahead tokens")
        if (
            isinstance(reserved_blocks, bool)
            or not isinstance(reserved_blocks, int)
            or reserved_blocks < 0
        ):
            raise ValueError("reserved_blocks must be non-negative")
        if not isinstance(full_sequence_must_fit, bool) or not isinstance(
            has_scheduled_reqs, bool
        ):
            raise TypeError("admission gate flags must be boolean")
        if (
            isinstance(decision_time, bool)
            or not isinstance(decision_time, (int, float))
            or not math.isfinite(float(decision_time))
        ):
            raise ValueError("decision_time must be finite")
        decision_time = float(decision_time)

        hit_blocks = tuple(frozen_new_computed_blocks.blocks[0])
        block_size = coordinator.block_size
        if num_new_local_computed_tokens != len(hit_blocks) * block_size:
            raise ValueError("frozen hit blocks do not match local computed tokens")
        max_cache_hit_tokens = max(request.num_tokens - 1, 0)
        max_cache_hit_tokens -= max_cache_hit_tokens % block_size
        if num_new_local_computed_tokens > max_cache_hit_tokens:
            raise ValueError("frozen hit list exceeds the valid prefix boundary")
        if num_new_local_computed_tokens + num_new_tokens > request.num_tokens:
            raise ValueError("frozen token plan exceeds the current request length")
        if len(request.block_hashes) < len(hit_blocks):
            raise ValueError("frozen hit list exceeds the request hash chain")

        pool = self.block_pool
        generations = pool.allocation_generations
        hit_generation_keys: list[tuple[int, int]] = []
        for index, block in enumerate(hit_blocks):
            if (
                block.block_id < 0
                or block.block_id >= len(pool.blocks)
                or pool.blocks[block.block_id] is not block
            ):
                raise RuntimeError("frozen hit block does not belong to this pool")
            if block.is_null or block.block_hash is None:
                raise RuntimeError("hard admission query requires full cached hits")
            if block.block_hash_num_tokens != (index + 1) * block_size:
                raise RuntimeError("frozen hit is not a full prefix boundary")
            expected_hash = make_block_hash_with_group_id(
                request.block_hashes[index], 0
            )
            if block.block_hash != expected_hash:
                raise RuntimeError("frozen hit list is not the candidate prefix")
            if pool.cached_block_hash_to_block.get_one_block(
                expected_hash
            ) is not block or not pool.cached_block_hash_to_block.contain(
                expected_hash, block.block_id
            ):
                raise RuntimeError("frozen hit is not the current cache-map selection")
            generation_key = (block.block_id, generations[block.block_id])
            hit_generation_keys.append(generation_key)
        if len(set(hit_generation_keys)) != len(hit_generation_keys):
            raise RuntimeError("hard admission query rejects duplicate hit generations")
        max_hit_blocks = min(
            len(request.block_hashes), max_cache_hit_tokens // block_size
        )
        if len(hit_blocks) < max_hit_blocks:
            next_hash = make_block_hash_with_group_id(
                request.block_hashes[len(hit_blocks)], 0
            )
            if pool.cached_block_hash_to_block.get_one_block(next_hash) is not None:
                raise RuntimeError("frozen hit list is not the complete longest prefix")

        requested_ids = tuple(dict.fromkeys(lease_ids))
        release_view = pool.get_hard_kv_lease_counterfactual(requested_ids)
        active_leases = {lease.lease_id: lease for lease in pool.get_hard_kv_leases()}
        for lease_id in requested_ids:
            lease = active_leases[lease_id]
            if decision_time < lease.acquired_at or decision_time >= lease.deadline:
                raise RuntimeError(
                    "hard admission query requires an active on-time lease"
                )

        reclaimable_generations = set(release_view.marginal_reclaimable_generations)
        active_soft_generations = {
            (protection.physical_slot, protection.allocation_generation)
            for protection in pool._ttl_protections.values()
            if protection.deadline is None or decision_time < protection.deadline
        }
        if reclaimable_generations.intersection(active_soft_generations):
            raise RuntimeError(
                "hard admission query excludes soft-protected release generations"
            )
        evictable_hits_now = sum(block.ref_cnt == 0 for block in hit_blocks)
        candidate_overlap_blocks = len(
            set(hit_generation_keys).intersection(reclaimable_generations)
        )
        evictable_hits_after = evictable_hits_now + candidate_overlap_blocks
        marginal_reclaimable_blocks = release_view.marginal_reclaimable_blocks
        if not 0 <= candidate_overlap_blocks <= marginal_reclaimable_blocks:
            raise RuntimeError("candidate overlap exceeds marginal release capacity")
        effective_capacity_gain = marginal_reclaimable_blocks - candidate_overlap_blocks

        new_computed_block_list = frozen_new_computed_blocks.blocks
        num_local_computed_tokens = num_new_local_computed_tokens
        total_computed_tokens = min(num_local_computed_tokens, self.max_model_len)
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        full_demand_now = coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=full_num_tokens,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=0,
            total_computed_tokens=total_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
        )
        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens, self.max_model_len
        )
        step_demand_now = coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=0,
            total_computed_tokens=num_local_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        watermark_blocks = (
            self.watermark_blocks
            if has_scheduled_reqs
            and request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            else 0
        )
        free_blocks_now = release_view.free_blocks
        free_blocks_after = release_view.counterfactual_free_blocks
        full_required_now = full_demand_now + watermark_blocks
        full_required_after = full_required_now + candidate_overlap_blocks
        full_feasible_now = (
            not full_sequence_must_fit or full_required_now <= free_blocks_now
        )
        full_feasible_after = (
            not full_sequence_must_fit or full_required_after <= free_blocks_after
        )
        step_required_now = step_demand_now + watermark_blocks
        step_required_after = step_required_now + candidate_overlap_blocks
        step_available_now = free_blocks_now - reserved_blocks
        step_available_after = free_blocks_after - reserved_blocks
        step_feasible_now = step_required_now <= step_available_now
        step_feasible_after = step_required_after <= step_available_after
        feasible_now = full_feasible_now and step_feasible_now
        feasible_after = full_feasible_after and step_feasible_after

        full_slack_delta = (free_blocks_after - full_required_after) - (
            free_blocks_now - full_required_now
        )
        step_slack_delta = (step_available_after - step_required_after) - (
            step_available_now - step_required_now
        )
        if (
            full_required_after - full_required_now != candidate_overlap_blocks
            or step_required_after - step_required_now != candidate_overlap_blocks
            or full_slack_delta != effective_capacity_gain
            or step_slack_delta != effective_capacity_gain
            or (feasible_now and not feasible_after)
        ):
            raise RuntimeError("hard admission counterfactual invariant failed")

        blocking_gates_now = tuple(
            gate
            for gate, blocked in (
                ("full", full_sequence_must_fit and not full_feasible_now),
                ("step", not step_feasible_now),
            )
            if blocked
        )
        blocking_gates_after = tuple(
            gate
            for gate, blocked in (
                ("full", full_sequence_must_fit and not full_feasible_after),
                ("step", not step_feasible_after),
            )
            if blocked
        )
        return HardKVAdmissionCounterfactual(
            lease_ids=requested_ids,
            candidate_request_id=request.request_id,
            decision_time=decision_time,
            referenced_blocks=release_view.referenced_blocks,
            marginal_reclaimable_blocks=marginal_reclaimable_blocks,
            candidate_overlap_blocks=candidate_overlap_blocks,
            effective_capacity_gain=effective_capacity_gain,
            prefix_hit_blocks=len(hit_blocks),
            evictable_prefix_hit_blocks_now=evictable_hits_now,
            evictable_prefix_hit_blocks_after=evictable_hits_after,
            free_blocks_now=free_blocks_now,
            free_blocks_after=free_blocks_after,
            watermark_blocks=watermark_blocks,
            reserved_blocks=reserved_blocks,
            full_gate_enabled=full_sequence_must_fit,
            full_required_blocks_now=(
                full_required_now if full_sequence_must_fit else None
            ),
            full_required_blocks_after=(
                full_required_after if full_sequence_must_fit else None
            ),
            full_available_blocks_now=(
                free_blocks_now if full_sequence_must_fit else None
            ),
            full_available_blocks_after=(
                free_blocks_after if full_sequence_must_fit else None
            ),
            full_feasible_now=full_feasible_now,
            full_feasible_after=full_feasible_after,
            step_required_blocks_now=step_required_now,
            step_required_blocks_after=step_required_after,
            step_available_blocks_now=step_available_now,
            step_available_blocks_after=step_available_after,
            step_feasible_now=step_feasible_now,
            step_feasible_after=step_feasible_after,
            feasible_now=feasible_now,
            feasible_after=feasible_after,
            kv_admission_flip=not feasible_now and feasible_after,
            blocking_gates_now=blocking_gates_now,
            blocking_gates_after=blocking_gates_after,
        )

    def reserve_cached_prefix(
        self,
        request: Request,
        max_blocks: int,
    ) -> list[KVCacheBlock]:
        """Temporarily pin an idle reusable prefix during admission."""
        if (
            not self.enable_caching
            or request.skip_reading_prefix_cache
            or max_blocks <= 0
        ):
            return []

        max_cache_hit_length = min(
            request.num_tokens - 1,
            max_blocks * self.block_pool.hash_block_size,
        )
        computed_blocks, _ = self.coordinator.find_longest_cache_hit(
            request.block_hashes,
            max_cache_hit_length,
        )
        blocks = [
            block
            for group_blocks in computed_blocks
            for block in group_blocks
            if block.ref_cnt == 0 and not block.is_null
        ]
        unique_blocks = list({block.block_id: block for block in blocks}.values())
        self.block_pool.touch(unique_blocks)
        return unique_blocks

    def release_reserved_prefix(self, blocks: list[KVCacheBlock]) -> None:
        """Release references acquired by :meth:`reserve_cached_prefix`."""
        self.block_pool.free_blocks(reversed(blocks))

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
    ) -> KVCacheBlocks | None:
        """Add slots for a request with new tokens to append.

        Args:
            request: The request to allocate slots.
            num_new_tokens: The number of new tokens to be allocated and computed.
            num_new_computed_tokens: The number of new computed tokens just
                hitting the prefix caching, excluding external tokens.
            new_computed_blocks: The cached blocks for the above new computed
                tokens, grouped as a tuple by kv cache groups.
            num_lookahead_tokens: The number of speculative tokens to allocate.
                This is used by spec decode proposers with kv-cache such
                as eagle.
            num_external_computed_tokens: The number of tokens that their
                KV caches are not cached by vLLM but cached by the connector.
            delay_cache_blocks: Whether to skip caching the blocks. This is
                used by P/D when allocating blocks used in a KV transfer
                which will complete in a future step.
            num_encoder_tokens: The number of encoder tokens to allocate for
                cross-attention in encoder-decoder models(e.g., Whisper).
                For decoder-only models, this should be 0.
            full_sequence_must_fit: Only allocate blocks if the KV cache has enough
                free blocks to hold the full sequence, accounting for prefix cache hits
                and sliding window. Used as an admission gate to prevent over-admitting
                requests when chunked prefill would otherwise only check the first chunk
            reserved_blocks: Number of free blocks that must be left available for
                other in-flight sequences to complete. The actual allocation is only
                made if it fits within (free blocks - reserved_blocks). Used to gate
                async KV-connector loads so their initial allocation cannot consume
                blocks an already in-flight (prefilling) sequence is relying on.
            has_scheduled_reqs: Whether any requests are already scheduled to run
                this step, controls whether watermark is applied.

        Blocks layout:
        ```
        ----------------------------------------------------------------------
        | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
        ----------------------------------------------------------------------
                                                  |   < to be computed >     |
        ----------------------------------------------------------------------
                                  |            < to be allocated >           |
        ----------------------------------------------------------------------
                                  | < to be cached (roughly, |
                                  | details below)>          |
        ----------------------------------------------------------------------
        | Prefix-cached tokens from either vLLM   |
        | or connector. Can be safely removed if  |
        | they are outside sliding window.        |
        ----------------------------------------------------------------------
        |   < cached by vLLM >    | not cached by |
                                  | vLLM, but     |
        | ref_cnt  | ref_cnt not  | cached by     |
        | increased| increased yet| connector     |
        ----------------------------------------------------------------------
        ```

        Abbrivations:

        ```
        comp      = request.num_computed_tokens
        new_comp  = num_new_computed_tokens
                  = len(new_computed_blocks) * block_size
        ext_comp  = num_external_computed_tokens, cached by the connector
        new       = num_new_tokens, including unverified draft tokens
        lookahead = num_lookahead_tokens
        ```

        NOTE: for new tokens which include both verified and unverified draft
        tokens, we only cache the verified tokens (by capping the number at
        `request.num_tokens`).

        The allocation has three stages:
        - Free unnecessary blocks in `comp` and check
           if we have sufficient free blocks (return None if not).
        - Handle prefix tokens (`comp + new_comp + ext_comp`):
            - Free unnecessary blocks (e.g. outside sliding window)
            - Allocate new blocks for `ext_comp` tokens inside
              sliding window
        - Allocate new blocks for tokens to be computed (`new + lookahead`)

        Returns:
            A list of new allocated blocks.
        """
        # When loading KV data asynchronously, we may have zero new tokens to
        # compute while still allocating slots for externally computed tokens.
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError(
                "num_new_tokens must be greater than 0 when there are no "
                "external computed tokens"
            )

        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )

        watermark_blocks = 0
        # The watermark is applied to waiting/preempted requests only, and only
        # when there's at least one request already scheduled.
        if has_scheduled_reqs and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            watermark_blocks = self.watermark_blocks

        if full_sequence_must_fit:
            # First check and fail if the full request sequence won't fit.
            full_num_tokens = min(request.num_tokens, self.max_model_len)

            num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
            )
            required_blocks = num_blocks_to_allocate + watermark_blocks
            if required_blocks > self.block_pool.get_num_free_blocks():
                return None

        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens, self.max_model_len
        )

        # Free the blocks that are skipped during the attention computation
        # (e.g., tokens outside the sliding window).
        # We can do this even if we cannot schedule this request due to
        # insufficient free blocks.
        # Should call this function before allocating new blocks to reduce
        # the number of evicted blocks.
        self.block_pool.sync_request_bindings(
            request,
            self.coordinator.get_blocks(request.request_id),
            reason="before_skipped_blocks",
        )
        self.coordinator.remove_skipped_blocks(
            request.request_id,
            total_computed_tokens,
            num_prompt_tokens=request.num_prompt_tokens,
        )
        self.block_pool.sync_request_bindings(
            request,
            self.coordinator.get_blocks(request.request_id),
            reason="skipped_blocks",
        )

        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        # Keep `reserved_blocks` free for other in-flight sequences, and an
        # additional watermark of headroom for waiting/preempted admissions.
        available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
        required_blocks = num_blocks_to_allocate + watermark_blocks
        if required_blocks > available_blocks:
            # Cannot allocate new blocks
            return None

        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            # Append the new computed blocks to the request blocks until now to
            # avoid the case where the new blocks cannot be allocated.
            self.coordinator.allocate_new_computed_blocks(
                request_id=request.request_id,
                new_computed_blocks=new_computed_block_list,
                num_local_computed_tokens=num_local_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
            )

        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )
        self.block_pool.sync_request_bindings(
            request,
            self.coordinator.get_blocks(request.request_id),
            reason="allocation",
        )

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        if not self.enable_caching or delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        # NOTE(woosuk): We want to commit (cache) up to num_local_computed_tokens
        # + num_external_computed_tokens + num_new_tokens, but must exclude
        # "non-committable" tokens (e.g., draft tokens that could be rejected).
        # Therefore, we cap the number at `request.num_tokens`, ensuring only
        # "finalized" tokens are cached.
        num_tokens_to_cache = min(
            total_computed_tokens + num_new_tokens,
            request.num_tokens,
        )
        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        return self.create_kv_cache_blocks(new_blocks)

    def free(self, request: Request) -> None:
        """Free the blocks allocated for the request.
        We free the blocks in reverse order so that the tail blocks are evicted
        first when caching is enabled.

        Args:
            request: The request to free the blocks.
        """
        grouped_blocks = self.coordinator.get_blocks(request.request_id)
        self.block_pool.sync_request_bindings(
            request,
            grouped_blocks,
            reason="before_request_free",
        )
        self.refresh_ttl_protection(request, grouped_blocks)
        self.block_pool.sync_request_bindings(
            request,
            self.empty_kv_cache_blocks.blocks,
            reason="request_free",
        )
        self.coordinator.free(request.request_id)
        if self.block_pool._is_workflow_terminal(request):
            self.block_pool.close_workflow_lifecycle(request)

    def refresh_ttl_protection(
        self,
        request: Request,
        grouped_blocks: tuple[list[KVCacheBlock], ...],
        allocation_bindings: Sequence[GPUAllocationBinding] = (),
    ) -> None:
        """Refresh TTLs when the supplied blocks become eviction candidates."""

        self.block_pool.refresh_ttl_protection(
            request,
            grouped_blocks,
            allocation_bindings,
        )

    def remove_skipped_blocks(
        self,
        request_id: str,
        total_computed_tokens: int,
        num_prompt_tokens: int | None = None,
        request: Request | None = None,
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
            num_prompt_tokens: Optional prompt length for R-SWA gap eviction.
        """
        if request is not None:
            self.block_pool.sync_request_bindings(
                request,
                self.coordinator.get_blocks(request_id),
                reason="before_skipped_blocks",
            )
        self.coordinator.remove_skipped_blocks(
            request_id, total_computed_tokens, num_prompt_tokens
        )
        if request is not None:
            self.block_pool.sync_request_bindings(
                request,
                self.coordinator.get_blocks(request_id),
                reason="skipped_blocks",
            )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Pop the request's bookkeeping and return its blocks without
        returning them to the block pool. The caller must eventually free
        them in reverse order (so that tail blocks are evicted first).

        Args:
            request: The request to pop the blocks for.

        Returns:
            The request's blocks in allocation order.
        """
        grouped_blocks = self.coordinator.get_blocks(request.request_id)
        self.block_pool.sync_request_bindings(
            request,
            grouped_blocks,
            reason="before_deferred_free",
        )
        blocks = self.coordinator.pop_blocks_for_free(request.request_id)
        self.block_pool.sync_request_bindings(
            request,
            self.empty_kv_cache_blocks.blocks,
            reason="deferred_free",
        )
        return blocks

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        self.block_pool.evict_blocks(block_ids)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.
        """
        if not self.block_pool.reset_prefix_cache():
            return False
        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.reset = True
        return True

    def close_lifecycle_run(self) -> None:
        """Close and persist every idle strict GPU allocation generation."""

        self.block_pool.close_lifecycle_run(reason="run_end")
        self._drain_gpu_lifecycle_records()

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """Calculate the number of common prefix blocks for each kv cache group.

        The function selects a running request and iterates through its blocks.
        A block is considered a common prefix block if ALL requests with
        allocated KV cache share it (i.e., ref_cnt equals the number of entries
        in req_to_blocks).

        NOTE(woosuk): The number of requests with allocated KV cache is **greater
        than or equal to** the number of requests scheduled in the current step.
        This is because having allocated KV cache only indicates that:
        1. The request has not yet finished, and
        2. The request holds its blocks unfreed.

        While all scheduled requests must have allocated KV cache, the inverse
        is not necessarily true. There may be requests with allocated KV cache
        that are not scheduled in the current step.

        This can result in an edge case where the number of common prefix blocks
        is 0, even though all scheduled requests share a common prefix. This
        occurs because there may be unscheduled requests that do not share the
        common prefix. Currently, this case cannot be easily detected, so the
        function returns 0 in such cases.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache
            group.
        """
        return self.coordinator.get_num_common_prefix_blocks(running_request_id)

    def take_events(self) -> list[KVCacheEvent]:
        """Take the KV cache events from the block pool.

        Returns:
            A list of KV cache events.
        """
        self._drain_gpu_lifecycle_records()
        events = self.block_pool.take_events()
        for event in events:
            if not isinstance(event, BlockStored):
                continue
            if event.group_idx is None:
                continue
            if event.group_idx < 0 or event.group_idx >= len(
                self.kv_cache_event_metadata
            ):
                logger.warning(
                    "Group index `%s` not in KV cache metadata", event.group_idx
                )
                continue
            # Annotate here so BlockPool can keep emitting structural cache
            # events without owning semantic KV cache spec metadata.
            kind, sliding_window = self.kv_cache_event_metadata[event.group_idx]
            event.kv_cache_spec_kind = kind
            event.kv_cache_spec_sliding_window = sliding_window
        return events

    def _drain_gpu_lifecycle_records(self) -> None:
        for record in self.block_pool.take_gpu_lifecycle_records():
            self._write_gpu_lifecycle_record(record)

    def _write_gpu_lifecycle_record(self, record: GPULifecycleRecord) -> None:
        owner = record.owner_snapshot
        group_idx = record.group_idx
        if owner is None or owner.offload_lifecycle_accounting is not True:
            raise ValueError("canonical GPU lifecycle record requires a strict owner")
        if group_idx is None:
            raise ValueError("canonical GPU lifecycle record requires a group index")
        if not record.operation_id or not record.event_id:
            raise ValueError("canonical GPU lifecycle record requires stable event IDs")
        byte_count = (
            self._page_size_for_group(group_idx)
            if record.action in {"allocate", "evict"}
            else 0
        )
        self._append_gpu_canonical_event(
            record,
            owner,
            group_idx,
            byte_count=byte_count,
        )

    @staticmethod
    def _validate_record_binding(
        record: GPULifecycleRecord,
        binding: GPUAllocationBinding,
    ) -> None:
        if (
            binding.physical_slot != record.physical_slot
            or binding.allocation_generation != record.allocation_generation
        ):
            raise ValueError("GPU lifecycle binding does not match its allocation")

    def _page_size_for_group(self, group_idx: int) -> int:
        if group_idx < 0 or group_idx >= len(self._gpu_group_page_sizes):
            raise ValueError(f"GPU lifecycle group index out of range: {group_idx}")
        byte_count = self._gpu_group_page_sizes[group_idx]
        if not isinstance(byte_count, int) or isinstance(byte_count, bool):
            raise ValueError(f"GPU lifecycle page size is not an integer: {byte_count}")
        if byte_count <= 0:
            raise ValueError(f"GPU lifecycle page size must be positive: {byte_count}")
        return byte_count

    def _append_gpu_canonical_event(
        self,
        record: GPULifecycleRecord,
        owner: TTLOwnerSnapshot,
        group_idx: int,
        *,
        byte_count: int,
    ) -> None:
        if record.physical_slot < 0 or record.allocation_generation <= 0:
            raise ValueError("GPU lifecycle record requires a real allocation")
        if group_idx < 0 or group_idx >= len(self._gpu_group_page_sizes):
            raise ValueError(f"GPU lifecycle group index out of range: {group_idx}")
        if byte_count < 0:
            raise ValueError("GPU lifecycle byte count must be non-negative")

        params = {
            "offload_lifecycle_accounting": True,
            "offload_trace_file": owner.offload_trace_file,
            "offload_trace_id": owner.offload_trace_id,
            "offload_run_id": owner.offload_run_id,
            "offload_phase": owner.offload_phase,
            "offload_workflow_id": owner.workflow_id,
        }
        identity = lifecycle_identity_from_params(owner.request_id or "", params)
        assert identity is not None
        blocks = (
            LifecycleBlockRef(
                block_id=f"gpu:{record.physical_slot}",
                identity_kind="physical_slot",
                allocation_generation=record.allocation_generation,
                byte_count=byte_count,
            ),
        )
        timestamp_ns = int(record.timestamp * 1_000_000_000)
        registered_timestamp_ns = (
            int(record.registered_at * 1_000_000_000)
            if record.registered_at is not None
            else None
        )
        deadline_timestamp_ns = None
        if record.action == "lease" and record.status == "scheduled":
            deadline_timestamp_ns = (
                int(record.deadline * 1_000_000_000)
                if record.deadline is not None
                else (1 << 63) - 1
            )
        observation_timestamp_ns = (
            int(record.observation_at * 1_000_000_000)
            if record.observation_at is not None
            else None
        )
        source_tier, target_tier = {
            "allocate": ("free", "gpu"),
            "evict": ("gpu", "free"),
        }.get(record.action, ("gpu", "gpu"))
        append_lifecycle_event(
            identity,
            source="gpu_block_pool",
            action=record.action,
            status=record.status,
            operation_id=record.operation_id,
            reason=record.reason,
            source_tier=source_tier,
            target_tier=target_tier,
            blocks=blocks,
            parent_event_id=record.parent_event_id,
            observed_byte_count=(None if record.status == "scheduled" else byte_count),
            timestamp_ns=timestamp_ns,
            event_id=record.event_id,
            binding_kind=record.binding_kind,
            binding_id=record.binding_id,
            mapping_id=record.mapping_id,
            content_handle=(
                bytes(record.content_handle).hex()
                if record.content_handle is not None
                else None
            ),
            lease_id=record.lease_id,
            registered_timestamp_ns=registered_timestamp_ns,
            deadline_timestamp_ns=deadline_timestamp_ns,
            observation_timestamp_ns=observation_timestamp_ns,
            extra={
                "group_idx": group_idx,
                "physical_slot": record.physical_slot,
                "allocation_generation": record.allocation_generation,
            },
        )

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        """Get the blocks of a request."""
        return self.create_kv_cache_blocks(self.coordinator.get_blocks(request_id))

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        """Get the block ids of a request."""
        return self.get_blocks(request_id).get_block_ids()

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request, if enabled.

        Args:
            request: The request to cache the blocks.
            num_computed_tokens: The number of computed tokens, including tokens
                that are already cached and tokens to be cached.
        """
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        # Only create new KVCacheBlocks for non-empty blocks
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks

    def take_new_block_ids(self) -> list[int]:
        """Drain and return new attention block IDs for zeroing."""
        ids: list[int] = []
        for mgr in self.coordinator.single_type_managers:
            ids.extend(mgr.take_new_block_ids())
        return ids

    def new_step_starts(self) -> None:
        """Called when a new step is started."""
        self.coordinator.new_step_starts()
