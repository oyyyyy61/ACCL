# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    BlockHashWithGroupId,
    ExternalBlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.request import Request

logger = init_logger(__name__)
_NO_TTL_PROTECTION = object()


@dataclass(frozen=True, slots=True)
class TTLOwnerSnapshot:
    """Request ownership available when TTL protection is registered."""

    request_id: str | None
    workflow_id: str | None
    offload_trace_id: str | None
    offload_trace_file: str | None
    offload_run_id: str | None
    offload_phase: str | None
    offload_owner: str | None
    ownership_epoch: int | None
    stream_prefill_session_id: str | None
    offload_lifecycle_accounting: bool


_MERGED_TTL_OWNER = TTLOwnerSnapshot(
    request_id=None,
    workflow_id=None,
    offload_trace_id=None,
    offload_trace_file=None,
    offload_run_id=None,
    offload_phase=None,
    offload_owner=None,
    ownership_epoch=None,
    stream_prefill_session_id=None,
    offload_lifecycle_accounting=False,
)


@dataclass(frozen=True, slots=True)
class GPUAllocationBinding:
    """Immutable request ownership for one real GPU allocation."""

    physical_slot: int
    allocation_generation: int
    group_idx: int
    owner_snapshot: TTLOwnerSnapshot
    binding_kind: Literal["request", "workflow_retention"] = "request"
    binding_id: str | None = None
    bind_event_id: str | None = None


@dataclass(slots=True)
class GPUAllocationState:
    """One physical slot generation, retained until canonical closure."""

    physical_slot: int
    allocation_generation: int
    allocation_reason: str
    allocated_at: float
    producer_binding: GPUAllocationBinding | None = None
    allocation_event_id: str | None = None


@dataclass(slots=True)
class GPUContentMapping:
    """One content handle mapped to a live physical slot generation."""

    content_handle: BlockHashWithGroupId
    physical_slot: int
    allocation_generation: int
    group_idx: int
    mapped_at: float
    map_reason: str
    mapping_id: str | None = None
    map_event_id: str | None = None


@dataclass(frozen=True, slots=True)
class TTLProtection:
    """TTL policy bound to one GPU allocation and one logical owner."""

    content_handle: BlockHashWithGroupId
    physical_slot: int
    allocation_generation: int
    owner_snapshot: TTLOwnerSnapshot
    logical_block_id: int
    segment_id: str | None
    registered_at: float
    deadline: float | None
    policy_reason: str
    allocation_binding: GPUAllocationBinding | None
    retention_binding: GPUAllocationBinding | None = None
    lease_id: str | None = None
    lease_event_id: str | None = None
    lease_generation: int = 0


@dataclass(frozen=True, slots=True)
class HardKVLeaseBlock:
    """One generation-bound physical reference held by a hard KV lease."""

    physical_slot: int
    allocation_generation: int
    content_handles: tuple[BlockHashWithGroupId, ...]


@dataclass(frozen=True, slots=True)
class HardKVLeaseLineage:
    """Exact adjacent-turn lineage for scheduler-managed hard leases."""

    workflow_id: str
    source_turn_index: int
    expected_child_turn_index: int
    run_id: str
    phase: str
    trace_id: str
    trace_file: str
    operation_id: str
    parent_event_id: str | None = None


@dataclass(frozen=True, slots=True)
class HardKVLease:
    """A bounded owner reference that removes cached KV from the free pool."""

    lease_id: str
    owner_request_id: str
    acquired_at: float
    deadline: float
    blocks: tuple[HardKVLeaseBlock, ...]
    renewed_at: float | None = None
    lineage: HardKVLeaseLineage | None = None


@dataclass(frozen=True, slots=True)
class HardKVLeaseTombstone:
    """Bounded terminal replay state for one hard KV lease handle."""

    lease_id: str
    owner_request_id: str
    terminal_at: float
    terminal_status: Literal["completed", "cancelled"]
    reason: str


@dataclass(frozen=True, slots=True)
class HardKVLeaseEvent:
    """One auditable transition for one leased physical generation."""

    schema: Literal["hard_kv_lease_event_v1"]
    event_id: str
    event_type: Literal["acquired", "renewed", "terminal"]
    timestamp: float
    lease_id: str
    owner_request_id: str
    workflow_id: str | None
    source_turn_index: int | None
    expected_child_turn_index: int | None
    run_id: str | None
    phase: str | None
    trace_id: str | None
    trace_file: str | None
    operation_id: str
    parent_event_id: str | None
    aggregate_event_id: str
    aggregate_scope: Literal["lease_set"]
    physical_slot: int
    allocation_generation: int
    content_handles: tuple[BlockHashWithGroupId, ...]
    acquired_at: float
    deadline: float
    terminal_status: Literal["completed", "cancelled"] | None
    reason: str
    set_marginal_reclaimable_blocks: int | None = None
    free_blocks_before: int | None = None
    free_blocks_after: int | None = None
    observed_free_delta: int | None = None


@dataclass(frozen=True, slots=True)
class HardKVLeaseCounterfactual:
    """Set-marginal free capacity for a collection of active leases."""

    lease_ids: tuple[str, ...]
    referenced_blocks: int
    marginal_reclaimable_blocks: int
    marginal_reclaimable_generations: tuple[tuple[int, int], ...]
    free_blocks: int
    counterfactual_free_blocks: int


@dataclass(frozen=True, slots=True)
class HardKVLeaseRelease:
    """Observed physical effect of one atomic hard-lease release."""

    requested_lease_ids: tuple[str, ...]
    released_lease_ids: tuple[str, ...]
    already_terminal_lease_ids: tuple[str, ...]
    terminal_compacted_lease_ids: tuple[str, ...]
    released_references: int
    marginal_reclaimable_blocks: int
    free_blocks_before: int
    free_blocks_after: int
    reason: str


@dataclass(frozen=True, slots=True)
class GPULifecycleRecord:
    """One canonical v2 transition produced by the GPU block pool."""

    event: str
    reason: str
    timestamp: float
    physical_slot: int
    allocation_generation: int
    content_handles: tuple[BlockHashWithGroupId, ...]
    protections: tuple[TTLProtection, ...]
    physical_release: bool
    bindings: tuple[GPUAllocationBinding, ...] = ()
    action: Literal["allocate", "evict", "map", "unmap", "bind", "release", "lease"] = (
        "allocate"
    )
    status: Literal["scheduled", "completed", "failed", "cancelled"] = "completed"
    operation_id: str = ""
    event_id: str = ""
    parent_event_id: str | None = None
    owner_snapshot: TTLOwnerSnapshot | None = None
    group_idx: int | None = None
    binding_kind: Literal["request", "workflow_retention"] | None = None
    binding_id: str | None = None
    mapping_id: str | None = None
    content_handle: BlockHashWithGroupId | None = None
    lease_id: str | None = None
    registered_at: float | None = None
    deadline: float | None = None
    observation_at: float | None = None


class BlockHashToBlockMap:
    """
    Cache of blocks that are used for prefix caching. It caches blocks
    from hash directly to a block or multiple blocks
    (i.e. {block_hash: KVCacheBlocks})
    - Mostly block_hash maps to a single KVCacheBlock, and KVCacheBlocks
        would simply be a KVCacheBlock.
    - Otherwise, KVCacheBlocks is a dict from {block_id: KVCacheBlock}

    A cached block is a full block with a block hash that can be used
    for prefix caching.
    The cached block may be used by running requests or in the
    free_block_queue that could potentially be evicted.

    NOTE #1: We currently don't de-duplicate the blocks in the cache,
    meaning that if a block becomes full and is cached, we don't check
    if there is already an identical block in the cache. This is because
    we want to make sure the allocated block IDs won't change so that
    block tables are append-only.
    NOTE #2: The union type is introduced in order to reduce GC costs
    from the inner dict.
    """

    def __init__(self):
        self._cache: dict[
            BlockHashWithGroupId, KVCacheBlock | dict[int, KVCacheBlock]
        ] = {}

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """
        Gets any block with the given block hash key.
        """
        blocks = self._cache.get(key)
        if blocks is not None:
            if isinstance(blocks, KVCacheBlock):
                return blocks
            if isinstance(blocks, dict):
                return next(iter(blocks.values()))
            self._unexpected_blocks_type(blocks)
        return None

    def contain(self, key: BlockHashWithGroupId, block_id: int) -> bool:
        """
        Checks whether the key maps to the given block ID.
        """
        blocks = self._cache.get(key)
        if blocks is None:
            return False
        if isinstance(blocks, KVCacheBlock):
            return blocks.block_id == block_id
        if isinstance(blocks, dict):
            return block_id in blocks
        self._unexpected_blocks_type(blocks)
        return False

    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        """
        Inserts the KVCacheBlock to the cache
        """
        blocks = self._cache.get(key)
        if blocks is None:
            # When key is not found, attach a single block to the key
            self._cache[key] = block
        elif isinstance(blocks, KVCacheBlock):
            # If there's a block with the same key, merge the original block
            # and the new block into a dict
            self._cache[key] = {blocks.block_id: blocks, block.block_id: block}
        elif isinstance(blocks, dict):
            # If it's already a dict, simply insert the block
            blocks[block.block_id] = block
        else:
            self._unexpected_blocks_type(blocks)

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        """
        Checks if block_hash exists and pop block_id from the cache
        """
        blocks = self._cache.pop(key, None)
        if blocks is None:
            # block_hash not found in the cache
            return None
        # TODO(Jialin): If key is found, block_id should always present
        # in blocks. We currently keep the original behaviour for safety.
        #
        # Will add block_id == blocks.block_id assertion and
        # use del blocks[block_id] instead as followup.
        if isinstance(blocks, KVCacheBlock):
            if blocks.block_id == block_id:
                return blocks
            # If the single block ID doesn't match, we should put the
            # block back (it should happen rarely)
            self._cache[key] = blocks
            return None
        if isinstance(blocks, dict):
            # Try to pop block_id from the block dict, and if dict still
            # contain blocks, put back to the cache.
            block = blocks.pop(block_id, None)
            if len(blocks) > 0:
                self._cache[key] = blocks
            return block
        self._unexpected_blocks_type(blocks)
        return None

    def __len__(self) -> int:
        return len(self._cache)

    def _unexpected_blocks_type(self, blocks: Any) -> None:
        raise AssertionError(f"Invalid KV cache block type {type(blocks)}")


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    It provides methods to allocate, free and cache the kv cache blocks. The
    free_block_queue stores the free blocks in eviction order to enable
    allocation, free, and cache eviction. The cached_block_hash_to_block
    maps between block hash and cached block to support finding cached blocks
    by their block hash.

    Args:
        num_gpu_blocks: The number of blocks in the pool.
        enable_caching: Whether to enable prefix caching.
        hash_block_size: The block size of which the block hashes are computed.
            The actual block size usually equals hash_block_size, but in cases
            where different KV cache groups have different block sizes, the
            actual block size can be a multiple of hash_block_size.
        enable_kv_cache_events: Whether to enable kv cache events.
        metrics_collector: Optional metrics collector for tracking block residency.
        enable_gpu_lifecycle_records: Whether to retain detailed GPU allocation
            records for an external audit consumer. Callers must drain them with
            `take_gpu_lifecycle_records`.
        hard_kv_lease_active_limit: Maximum number of simultaneously active hard
            lease handles.
        hard_kv_lease_tombstone_limit: Maximum number of detailed terminal
            handles retained for idempotent replay diagnostics.
        hard_kv_lease_event_limit: Maximum number of undrained per-block hard
            lease events.
        hard_kv_lease_epoch: Optional deterministic test epoch. Production pools
            generate a unique epoch.
    """

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        enable_gpu_lifecycle_records: bool = False,
        hard_kv_lease_active_limit: int = 65536,
        hard_kv_lease_tombstone_limit: int = 4096,
        hard_kv_lease_event_limit: int = 65536,
        hard_kv_lease_epoch: str | None = None,
    ):
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        limits = {
            "active": hard_kv_lease_active_limit,
            "tombstone": hard_kv_lease_tombstone_limit,
            "event": hard_kv_lease_event_limit,
        }
        for limit_name, limit in limits.items():
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise ValueError(
                    f"hard KV lease {limit_name} limit must be a positive integer"
                )
        if hard_kv_lease_epoch is None:
            hard_kv_lease_epoch = uuid.uuid4().hex
        if (
            not isinstance(hard_kv_lease_epoch, str)
            or not hard_kv_lease_epoch
            or ":" in hard_kv_lease_epoch
        ):
            raise ValueError(
                "hard KV lease epoch must be non-empty and cannot contain ':'"
            )
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        # All kv-cache blocks.
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx) for idx in range(num_gpu_blocks)
        ]
        self.enable_gpu_lifecycle_records = enable_gpu_lifecycle_records
        self._allocation_generations = [0] * num_gpu_blocks
        self._released_allocation_generations: list[int | None] | None = (
            [None] * num_gpu_blocks if enable_gpu_lifecycle_records else None
        )
        self._slot_content_handles: list[set[BlockHashWithGroupId]] | None = (
            [set() for _ in range(num_gpu_blocks)]
            if enable_gpu_lifecycle_records
            else None
        )
        self.gpu_lifecycle_records: list[GPULifecycleRecord] = []
        self._request_allocation_bindings: (
            dict[str, dict[tuple[int, int, int], GPUAllocationBinding]] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._allocation_producer_bindings: (
            dict[tuple[int, int], GPUAllocationBinding] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._request_binding_generations: (
            dict[tuple[int, int, int, str, str, str, str], int] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._gpu_allocation_states: (
            dict[tuple[int, int], GPUAllocationState] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._gpu_content_mappings: (
            dict[tuple[int, int, BlockHashWithGroupId], GPUContentMapping] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._mapping_generations: (
            dict[tuple[int, int, BlockHashWithGroupId], int] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._workflow_retention_bindings: (
            dict[
                tuple[int, int, int, str, str, str, str],
                GPUAllocationBinding,
            ]
            | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._retention_binding_generations: (
            dict[tuple[int, int, int, str, str, str, str], int] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._lease_generations: (
            dict[tuple[str, BlockHashWithGroupId, int, str | None], int] | None
        ) = {} if enable_gpu_lifecycle_records else None
        self._hard_kv_leases: dict[str, HardKVLease] = {}
        self._hard_kv_lease_refs: dict[tuple[int, int], set[str]] = {}
        self._hard_kv_lease_epoch = hard_kv_lease_epoch
        self._hard_kv_lease_issued_through = 0
        self._hard_kv_lease_active_limit = hard_kv_lease_active_limit
        self._hard_kv_lease_tombstone_limit = hard_kv_lease_tombstone_limit
        self._hard_kv_lease_event_limit = hard_kv_lease_event_limit
        self._hard_kv_lease_tombstones: OrderedDict[str, HardKVLeaseTombstone] = (
            OrderedDict()
        )
        self._hard_kv_lease_event_sequence = 0
        self._hard_kv_lease_events: list[HardKVLeaseEvent] = []
        self._hard_kv_lease_terminal_event_reservations = 0
        self.hard_kv_lease_stats: dict[str, int] = {
            "acquired_leases": 0,
            "acquired_references": 0,
            "renewed_leases": 0,
            "renewed_references": 0,
            "released_leases": 0,
            "released_references": 0,
            "reclaimed_blocks": 0,
            "expired_leases": 0,
            "terminal_compactions": 0,
        }
        # Free block queue that constructs and manipulates a doubly linked
        # list of free blocks (including eviction candidates when caching is
        # enabled).
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Cache for block lookup
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()
        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}
        self._ttl_protections: dict[
            tuple[
                int,
                int,
                BlockHashWithGroupId,
                TTLOwnerSnapshot,
                int,
                str | None,
            ],
            TTLProtection,
        ] = {}
        # Compatibility view for existing metrics and callers. Lifecycle
        # decisions use _ttl_protections so duplicate hashes remain isolated.
        self.ttl_protected_block_hashes: dict[BlockHashWithGroupId, float | None] = {}
        self.ttl_retention_stats: dict[str, int] = {
            "registered_blocks": 0,
            "refreshed_blocks": 0,
            "arrival_claimed_blocks": 0,
            "arrival_claim_released_blocks": 0,
            "owner_released_protections": 0,
            "skipped_evict_blocks": 0,
            "forced_evict_blocks": 0,
            # Legacy unit: hashes whose last protection expired.
            "expired_blocks": 0,
            # Detailed unit: individual slot/owner protections.
            "expired_protections": 0,
        }
        self.prefix_cache_evicted_blocks = 0

        # To represent a placeholder block with block_id=0.
        # The ref_cnt of null_block is not maintained, needs special care to
        # avoid freeing it.
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True
        self._allocation_generations[self.null_block.block_id] = 1

        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """Get the cached block by the block hash for each group in
        `kv_cache_group_ids`, or None if cache miss for any group.
        If there are duplicated blocks, we return the first block in the cache.

        Args:
            block_hash: The hash value of the block.
            kv_cache_group_ids: The ids of the KV cache groups.

        Returns:
            The cached blocks if exists, or None.
        """
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            block = self.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id
            )
            if not block:
                return None
            cached_blocks.append(block)
        return cached_blocks

    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
        block_mask: list[bool] | None = None,
    ) -> None:
        """Cache a list of full blocks for prefix caching.
        This function takes a list of blocks that will have their block hash
        metadata to be updated and cached. Given a request, it updates the
        metadata for each block and caching it in the
        `cached_block_hash_to_block`.
        The block hashes values are computed by the Request object immediately
        when it is created and when new tokens are appended.

        Args:
            request: The request to cache the blocks.
            blocks: All blocks in the request.
            num_cached_blocks: The number of blocks that are already cached.
            num_full_blocks: The number of blocks that are full and should
                be cached after this function.
            block_size: Number of tokens in each block.
            kv_cache_group_id: The id of the KV cache group.
            block_mask: Optional mask aligned with
                ``blocks[num_cached_blocks:num_full_blocks]``. When provided,
                blocks where the mask is False are skipped (treated like null
                blocks). Used by groups whose ``find_longest_cache_hit`` only
                consults a subset of blocks (e.g. SWA tail-window), so blocks
                that can never serve a hit stay out of the prefix-cache hash
                map.
        """
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        assert block_mask is None or len(block_mask) == len(new_full_blocks)
        if block_size == self.hash_block_size:
            # Common case.
            block_hashes: BlockHashList = request.block_hashes
        else:
            # block_size is a multiple of hash_block_size. This happens when
            # different KV cache groups have different block sizes.
            assert block_size % self.hash_block_size == 0
            block_hashes = BlockHashListWithBlockSize(
                request.block_hashes, self.hash_block_size, block_size
            )
        assert len(block_hashes) >= num_full_blocks

        new_block_hashes = block_hashes[num_cached_blocks:]
        new_hashes: list[ExternalBlockHash] | None = (
            [] if self.enable_kv_cache_events else None
        )
        for i, blk in enumerate(new_full_blocks):
            # Some blocks may be null or masked out when enabling sparse attention
            # like sliding window attention, or Mamba models with prefix-caching
            # in align mode. We skip null blocks here.
            if blk.is_null or (block_mask is not None and not block_mask[i]):
                continue
            block_hash = new_block_hashes[i]
            num_hash_tokens = (num_cached_blocks + i + 1) * block_size

            # Update and added the full block to the cache.
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, kv_cache_group_id
            )
            mapping_reason = "cache_insert"
            if blk.block_hash is not None:
                # The only valid case where a "new full block" already has a
                # hash is partial->full promotion of the same cache block.
                assert (
                    blk.block_hash_num_tokens is not None
                    and blk.block_hash_num_tokens < num_hash_tokens
                )
                removed_hashes = self._remove_cached_block_hashes(
                    blk, reason="hash_rekey"
                )
                self._emit_block_removed_events(removed_hashes)
                mapping_reason = "hash_rekey"
            self._insert_block_hash(
                block_hash_with_group_id,
                blk,
                num_tokens=num_hash_tokens,
                reason=mapping_reason,
            )
            self._maybe_register_ttl_protection(
                request=request,
                block=blk,
                logical_block_id=num_cached_blocks + i,
                block_hash_with_group_id=block_hash_with_group_id,
            )
            if new_hashes is not None:
                new_hashes.append(maybe_convert_block_hash(block_hash))

        if self.enable_kv_cache_events:
            if num_cached_blocks == 0:
                parent_block_hash: ExternalBlockHash | None = None
            else:
                parent_block_hash = maybe_convert_block_hash(
                    block_hashes[num_cached_blocks - 1]
                )

            # Calculate token range for the blocks being cached
            start_token_idx = num_cached_blocks * block_size
            end_token_idx = num_full_blocks * block_size

            # Generate extra keys for each block individually.
            # Each block may have different extra_keys (e.g., different MM
            # features, or cache_salt only for the first block).
            # Skip null/masked-out blocks to match the length of new_hashes.
            extra_keys_list: list[tuple[Any, ...] | None] = []
            curr_mm_idx = 0
            for i in range(num_cached_blocks, num_full_blocks):
                if blocks[i].is_null:
                    continue
                if block_mask is not None and not block_mask[i - num_cached_blocks]:
                    continue
                block_start = i * block_size
                block_end = block_start + block_size
                extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
                    request, block_start, block_end, curr_mm_idx
                )
                extra_keys_list.append(extra_keys)

            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=new_hashes,
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[start_token_idx:end_token_idx],
                    block_size=block_size,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=MEDIUM_GPU,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=extra_keys_list if extra_keys_list else None,
                    group_idx=kv_cache_group_id,
                )
            )

    def cache_partial_block(
        self,
        request: Request,
        block: KVCacheBlock,
        num_tokens: int,
        kv_cache_group_id: int,
        block_size: int,
    ) -> BlockHashWithGroupId | None:
        """Register a partial prefix-cache entry for an existing block.

        Prefix-cache keys normally identify full cache blocks. A partial entry
        makes an existing cache block reachable from a fine-grained prefix
        boundary inside that block without allocating or copying a new
        ``KVCacheBlock``.

        The partial entry is lookup metadata owned by ``block``. If ``block``
        has no primary hash, the key becomes its primary hash. If the block
        already has a primary hash, the partial entry is tracked in
        ``cached_block_hashes_by_block`` so eviction, reset, and promotion can
        remove every hash key that points to the block.

        Args:
            request: Request whose token IDs and block hashes define the
                partial entry.
            block: Existing cache block to make reachable from the partial
                prefix boundary.
            num_tokens: Prefix length represented by the partial entry. It
                must be a positive multiple of ``self.hash_block_size`` and
                cannot exceed the request's computed block hashes.
            kv_cache_group_id: KV cache group that owns the partial entry.
            block_size: Cache block size for the owning group. The partial
                entry hash itself is always the prefix-chain hash at
                ``num_tokens``; ``block_size`` is used to assert that the
                entry is partial within the owning cache block.

        Returns:
            The hash key with group ID if a partial entry can be registered;
            otherwise ``None`` for null blocks.
        """
        if block.is_null:
            return None

        assert block_size > self.hash_block_size
        assert block_size % self.hash_block_size == 0
        assert num_tokens % block_size != 0
        block_hash = self._get_partial_block_hash(request, num_tokens)
        num_hash_blocks = num_tokens // self.hash_block_size
        block_hash_with_group_id = make_block_hash_with_group_id(
            block_hash, kv_cache_group_id
        )
        already_cached = block.block_hash == block_hash_with_group_id or (
            self.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        )
        mapping_reason = "cache_insert"
        if (
            not already_cached
            and block.block_hash is not None
            and block.block_hash_num_tokens is not None
            and block.block_hash_num_tokens < num_hash_blocks * self.hash_block_size
        ):
            removed_hashes = self._remove_cached_block_hashes(
                block, reason="hash_rekey"
            )
            self._emit_block_removed_events(removed_hashes)
            mapping_reason = "hash_rekey"
        self._insert_block_hash(
            block_hash_with_group_id,
            block,
            num_tokens=num_hash_blocks * self.hash_block_size,
            reason=mapping_reason,
        )
        self._maybe_register_ttl_protection(
            request=request,
            block=block,
            logical_block_id=num_tokens // block_size,
            block_hash_with_group_id=block_hash_with_group_id,
        )
        if self.enable_kv_cache_events and not already_cached:
            parent_hash, block_start = self._get_partial_block_parent_hash_and_start(
                request, num_tokens
            )
            parent_block_hash = (
                maybe_convert_block_hash(parent_hash)
                if parent_hash is not None
                else None
            )
            block_end = num_tokens
            curr_mm_idx = -1 if block_start > 0 else 0
            extra_keys, _ = generate_block_hash_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=[maybe_convert_block_hash(block_hash)],
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[block_start:block_end],
                    block_size=block_end - block_start,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=MEDIUM_GPU,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=[extra_keys],
                    group_idx=kv_cache_group_id,
                )
            )
        return block_hash_with_group_id

    def _get_partial_block_hash(
        self,
        request: Request,
        num_tokens: int,
    ) -> BlockHash:
        assert num_tokens % self.hash_block_size == 0
        num_hash_blocks = num_tokens // self.hash_block_size
        assert 0 < num_hash_blocks <= len(request.block_hashes)

        # Each hash_block_size hash chains over its full prefix, so the partial
        # entry for any group block size is the hash at that prefix boundary.
        return request.block_hashes[num_hash_blocks - 1]

    def _get_partial_block_parent_hash_and_start(
        self,
        request: Request,
        num_tokens: int,
    ) -> tuple[BlockHash | None, int]:
        num_hash_blocks = num_tokens // self.hash_block_size
        parent_hash = (
            request.block_hashes[num_hash_blocks - 2] if num_hash_blocks > 1 else None
        )
        block_start = (num_hash_blocks - 1) * self.hash_block_size
        return parent_hash, block_start

    def _remove_cached_block_hashes(
        self,
        block: KVCacheBlock,
        *,
        reason: str = "cache_invalidation",
        record_lifecycle: bool = True,
    ) -> list[BlockHashWithGroupId]:
        generation = self._allocation_generations[block.block_id]
        affected_hard_leases = [
            lease
            for lease in self._hard_kv_leases.values()
            if any(
                block_ref.physical_slot == block.block_id
                and block_ref.allocation_generation == generation
                for block_ref in lease.blocks
            )
        ]
        if affected_hard_leases:
            self._preflight_hard_kv_lease_refs(affected_hard_leases)
            self._preflight_hard_kv_lease_terminal_events(affected_hard_leases)

        block_hashes: list[BlockHashWithGroupId] = []
        if block.block_hash is not None:
            block_hashes.append(block.block_hash)
        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))
        if not block_hashes:
            self._release_hard_kv_leases_for_block(
                block,
                reason=f"content_invalidated:{reason}",
            )
            return []

        removed_hashes: list[BlockHashWithGroupId] = []
        for block_hash in block_hashes:
            if (
                self.cached_block_hash_to_block.pop(block_hash, block.block_id)
                is not None
            ):
                removed_hashes.append(block_hash)
        block.reset_hash()
        self._release_hard_kv_leases_for_block(
            block,
            reason=f"content_invalidated:{reason}",
        )
        if removed_hashes and record_lifecycle:
            self._record_cache_mapping_removal(block, removed_hashes, reason)
        return removed_hashes

    def _emit_block_removed_events(
        self,
        block_hashes: list[BlockHashWithGroupId],
    ) -> None:
        if not self.enable_kv_cache_events:
            return
        for block_hash in block_hashes:
            self.kv_event_queue.append(
                BlockRemoved(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    medium=MEDIUM_GPU,
                    group_idx=get_group_id(block_hash),
                )
            )

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
        *,
        reason: str,
    ) -> None:
        if block.block_hash == block_hash_with_group_id:
            return

        if self.cached_block_hash_to_block.contain(
            block_hash_with_group_id, block.block_id
        ):
            return

        if block.block_hash is None:
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
        else:
            self.cached_block_hashes_by_block.setdefault(block.block_id, set()).add(
                block_hash_with_group_id
            )
        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)
        if self._slot_content_handles is not None:
            self._slot_content_handles[block.block_id].add(block_hash_with_group_id)
        self._register_gpu_content_mapping(
            block,
            block_hash_with_group_id,
            reason=reason,
        )

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.
        """
        return self._get_new_blocks(
            num_blocks,
            allocation_reason="free_pool_allocation",
        )

    def reserve_new_blocks(
        self,
        num_blocks: int,
        *,
        reason: str,
    ) -> list[KVCacheBlock]:
        """Reserve physical slots through the normal allocation lifecycle."""

        return self._get_new_blocks(num_blocks, allocation_reason=reason)

    def _get_new_blocks(
        self,
        num_blocks: int,
        *,
        allocation_reason: str,
    ) -> list[KVCacheBlock]:
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        decision_now = (
            time.monotonic()
            if self._ttl_protections or self.enable_gpu_lifecycle_records
            else 0.0
        )
        ret, forced_block_ids = self._pop_ttl_aware_free_blocks(
            num_blocks,
            decision_now=decision_now,
        )

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            for block in ret:
                reason = (
                    "forced_before_deadline"
                    if block.block_id in forced_block_ids
                    else "capacity"
                )
                self._maybe_evict_cached_block(
                    block,
                    reason=reason,
                    physical_release=True,
                    timestamp=decision_now,
                )
                self._allocate_slot(
                    block,
                    reason=allocation_reason,
                    timestamp=decision_now,
                )
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        else:
            for block in ret:
                self._record_physical_release(
                    block,
                    "capacity",
                    (),
                    timestamp=decision_now,
                )
                self._allocate_slot(
                    block,
                    reason=allocation_reason,
                    timestamp=decision_now,
                )
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret

    def _assert_no_hard_kv_lease_refs(
        self,
        block: KVCacheBlock,
        *,
        operation: str,
    ) -> None:
        generation = self._allocation_generations[block.block_id]
        lease_ids = self._hard_kv_lease_refs.get((block.block_id, generation))
        if lease_ids:
            raise RuntimeError(
                f"cannot {operation} slot {block.block_id}, generation "
                f"{generation} with active hard KV leases {sorted(lease_ids)}"
            )

    def _allocate_slot(
        self,
        block: KVCacheBlock,
        *,
        reason: str,
        timestamp: float,
    ) -> None:
        block_id = block.block_id
        self._assert_no_hard_kv_lease_refs(block, operation="allocate")
        self._allocation_generations[block_id] += 1
        generation = self._allocation_generations[block_id]
        allocation_states = self._gpu_allocation_states
        if allocation_states is not None:
            allocation_states[(block_id, generation)] = GPUAllocationState(
                physical_slot=block_id,
                allocation_generation=generation,
                allocation_reason=reason,
                allocated_at=timestamp,
            )

    @property
    def allocation_generations(self) -> tuple[int, ...]:
        """Return the current generation for every physical GPU slot."""

        return tuple(self._allocation_generations)

    def take_gpu_lifecycle_records(self) -> list[GPULifecycleRecord]:
        """Atomically take explicitly enabled GPU lifecycle records."""

        if not self.enable_gpu_lifecycle_records:
            self.gpu_lifecycle_records.clear()
            return []
        records = self.gpu_lifecycle_records
        self.gpu_lifecycle_records = []
        return records

    def sync_request_bindings(
        self,
        request: Request,
        grouped_blocks: tuple[Sequence[KVCacheBlock], ...],
        *,
        reason: str,
    ) -> None:
        """Synchronize audit ownership with a request's real block table.

        Bindings are audit-only and identify logical ownership independently
        from the block reference count. The first request to bind an allocation
        supplies its bounded producer lineage until that allocation is reused.
        """

        request_bindings = self._request_allocation_bindings
        if request_bindings is None:
            return

        request_id = self._optional_str(getattr(request, "request_id", None))
        if request_id is None:
            return
        owner_snapshot = self._snapshot_ttl_owner(request)
        previous = request_bindings.get(request_id, {})
        current: dict[tuple[int, int, int], GPUAllocationBinding] = {}
        for group_idx, blocks in enumerate(grouped_blocks):
            for block in blocks:
                if block.is_null:
                    continue
                physical_slot = block.block_id
                allocation_generation = self._allocation_generations[physical_slot]
                if allocation_generation <= 0:
                    continue
                key = (physical_slot, allocation_generation, group_idx)
                binding = previous.get(key)
                if binding is None or (
                    owner_snapshot.offload_lifecycle_accounting
                    and binding.binding_id is None
                ):
                    binding_id = None
                    bind_event_id = None
                    if owner_snapshot.offload_lifecycle_accounting:
                        self._validate_strict_gpu_owner(owner_snapshot)
                        binding_generations = self._request_binding_generations
                        if binding_generations is None:
                            raise RuntimeError(
                                "GPU lifecycle request-binding ledger is disabled"
                            )
                        binding_key = (
                            physical_slot,
                            allocation_generation,
                            group_idx,
                            owner_snapshot.offload_run_id or "",
                            owner_snapshot.offload_phase or "",
                            owner_snapshot.workflow_id or "",
                            owner_snapshot.request_id or "",
                        )
                        binding_generation = binding_generations.get(binding_key, 0) + 1
                        binding_generations[binding_key] = binding_generation
                        binding_base_id = self._gpu_binding_id(
                            owner_snapshot,
                            physical_slot,
                            allocation_generation,
                            group_idx,
                            "request",
                        )
                        binding_id = (
                            f"{binding_base_id}:generation:{binding_generation}"
                        )
                        bind_event_id = f"{binding_id}:bind:completed"
                    binding = GPUAllocationBinding(
                        physical_slot=physical_slot,
                        allocation_generation=allocation_generation,
                        group_idx=group_idx,
                        owner_snapshot=owner_snapshot,
                        binding_kind="request",
                        binding_id=binding_id,
                        bind_event_id=bind_event_id,
                    )
                    if binding_id is not None:
                        state = self._ensure_gpu_allocation_open(binding)
                        assert state.allocation_event_id is not None
                        self._append_gpu_lifecycle_record(
                            event="owner_bound",
                            action="bind",
                            status="completed",
                            reason=reason,
                            timestamp=time.monotonic(),
                            physical_slot=physical_slot,
                            allocation_generation=allocation_generation,
                            operation_id=f"{binding_id}:bind",
                            event_id=bind_event_id,
                            parent_event_id=state.allocation_event_id,
                            owner_snapshot=owner_snapshot,
                            group_idx=group_idx,
                            binding_kind="request",
                            binding_id=binding_id,
                            bindings=(binding,),
                        )
                current[key] = binding

        timestamp = time.monotonic()
        for key, binding in previous.items():
            if key in current:
                continue
            self._release_gpu_binding(binding, reason=reason, timestamp=timestamp)

        if current:
            request_bindings[request_id] = current
        else:
            request_bindings.pop(request_id, None)

    def get_request_bindings(self, request_id: str) -> tuple[GPUAllocationBinding, ...]:
        """Return an immutable audit snapshot for tests and diagnostics."""

        if self._request_allocation_bindings is None:
            return ()
        return tuple(self._request_allocation_bindings.get(request_id, {}).values())

    def _append_gpu_lifecycle_record(
        self,
        *,
        event: str,
        action: Literal[
            "allocate", "evict", "map", "unmap", "bind", "release", "lease"
        ],
        status: Literal["scheduled", "completed", "failed", "cancelled"],
        reason: str,
        timestamp: float,
        physical_slot: int,
        allocation_generation: int,
        operation_id: str,
        event_id: str,
        parent_event_id: str | None,
        owner_snapshot: TTLOwnerSnapshot,
        group_idx: int,
        content_handles: tuple[BlockHashWithGroupId, ...] = (),
        protections: tuple[TTLProtection, ...] = (),
        physical_release: bool = False,
        bindings: tuple[GPUAllocationBinding, ...] = (),
        binding_kind: Literal["request", "workflow_retention"] | None = None,
        binding_id: str | None = None,
        mapping_id: str | None = None,
        content_handle: BlockHashWithGroupId | None = None,
        lease_id: str | None = None,
        registered_at: float | None = None,
        deadline: float | None = None,
        observation_at: float | None = None,
    ) -> None:
        if not self.enable_gpu_lifecycle_records:
            return
        self.gpu_lifecycle_records.append(
            GPULifecycleRecord(
                event=event,
                reason=reason,
                timestamp=timestamp,
                physical_slot=physical_slot,
                allocation_generation=allocation_generation,
                content_handles=content_handles,
                protections=protections,
                physical_release=physical_release,
                bindings=bindings,
                action=action,
                status=status,
                operation_id=operation_id,
                event_id=event_id,
                parent_event_id=parent_event_id,
                owner_snapshot=owner_snapshot,
                group_idx=group_idx,
                binding_kind=binding_kind,
                binding_id=binding_id,
                mapping_id=mapping_id,
                content_handle=content_handle,
                lease_id=lease_id,
                registered_at=registered_at,
                deadline=deadline,
                observation_at=observation_at,
            )
        )

    @staticmethod
    def _validate_strict_gpu_owner(owner: TTLOwnerSnapshot) -> None:
        required = {
            "request_id": owner.request_id,
            "offload_trace_id": owner.offload_trace_id,
            "offload_trace_file": owner.offload_trace_file,
            "offload_run_id": owner.offload_run_id,
            "offload_phase": owner.offload_phase,
            "offload_workflow_id": owner.workflow_id,
        }
        for field, value in required.items():
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"strict GPU lifecycle accounting requires non-empty {field}"
                )

    @staticmethod
    def _gpu_allocation_prefix(
        owner: TTLOwnerSnapshot,
        physical_slot: int,
        allocation_generation: int,
        group_idx: int,
    ) -> str:
        return (
            f"gpu:{owner.offload_run_id}:{owner.offload_phase}:"
            f"{physical_slot}:{allocation_generation}:group:{group_idx}"
        )

    @classmethod
    def _gpu_binding_id(
        cls,
        owner: TTLOwnerSnapshot,
        physical_slot: int,
        allocation_generation: int,
        group_idx: int,
        binding_kind: Literal["request", "workflow_retention"],
    ) -> str:
        prefix = cls._gpu_allocation_prefix(
            owner,
            physical_slot,
            allocation_generation,
            group_idx,
        )
        return f"{prefix}:binding:{binding_kind}:{owner.workflow_id}:{owner.request_id}"

    def _ensure_gpu_allocation_open(
        self,
        binding: GPUAllocationBinding,
    ) -> GPUAllocationState:
        allocation_states = self._gpu_allocation_states
        producer_bindings = self._allocation_producer_bindings
        if allocation_states is None or producer_bindings is None:
            raise RuntimeError("GPU lifecycle allocation ledger is disabled")
        key = (binding.physical_slot, binding.allocation_generation)
        state = allocation_states.get(key)
        if state is None:
            raise ValueError(f"strict GPU binding has no live allocation: {key}")
        if state.allocation_event_id is not None:
            producer = state.producer_binding
            if producer is None or producer_bindings.get(key) != producer:
                raise ValueError(f"strict GPU allocation lost producer lineage: {key}")
            if producer.group_idx != binding.group_idx:
                raise ValueError("shared GPU allocation crossed KV cache groups")
            producer_owner = producer.owner_snapshot
            binding_owner = binding.owner_snapshot
            if (
                producer_owner.offload_run_id != binding_owner.offload_run_id
                or producer_owner.offload_phase != binding_owner.offload_phase
            ):
                raise ValueError("shared GPU allocation crossed lifecycle run or phase")
            return state

        owner = binding.owner_snapshot
        self._validate_strict_gpu_owner(owner)
        prefix = self._gpu_allocation_prefix(
            owner,
            binding.physical_slot,
            binding.allocation_generation,
            binding.group_idx,
        )
        allocation_event_id = f"{prefix}:allocate:completed"
        state.producer_binding = binding
        state.allocation_event_id = allocation_event_id
        producer_bindings[key] = binding
        self._append_gpu_lifecycle_record(
            event="allocated",
            action="allocate",
            status="completed",
            reason=state.allocation_reason,
            timestamp=state.allocated_at,
            physical_slot=binding.physical_slot,
            allocation_generation=binding.allocation_generation,
            operation_id=f"{prefix}:allocate",
            event_id=allocation_event_id,
            parent_event_id=None,
            owner_snapshot=owner,
            group_idx=binding.group_idx,
            bindings=(binding,),
        )
        mappings = self._gpu_content_mappings
        if mappings is not None:
            pending = sorted(
                (
                    mapping
                    for mapping_key, mapping in mappings.items()
                    if mapping_key[:2] == key and mapping.map_event_id is None
                ),
                key=lambda mapping: (mapping.mapped_at, bytes(mapping.content_handle)),
            )
            for mapping in pending:
                self._open_gpu_content_mapping(mapping, state)
        return state

    def _release_gpu_binding(
        self,
        binding: GPUAllocationBinding,
        *,
        reason: str,
        timestamp: float,
    ) -> None:
        if binding.binding_id is None:
            return
        if binding.bind_event_id is None:
            raise ValueError("strict GPU binding has no bind event")
        event_id = f"{binding.binding_id}:release:completed"
        self._append_gpu_lifecycle_record(
            event=(
                "owner_released"
                if binding.binding_kind == "request"
                else "retention_released"
            ),
            action="release",
            status="completed",
            reason=reason,
            timestamp=timestamp,
            physical_slot=binding.physical_slot,
            allocation_generation=binding.allocation_generation,
            operation_id=f"{binding.binding_id}:release",
            event_id=event_id,
            parent_event_id=binding.bind_event_id,
            owner_snapshot=binding.owner_snapshot,
            group_idx=binding.group_idx,
            binding_kind=binding.binding_kind,
            binding_id=binding.binding_id,
            bindings=(binding,),
        )

    def _register_gpu_content_mapping(
        self,
        block: KVCacheBlock,
        content_handle: BlockHashWithGroupId,
        *,
        reason: str,
    ) -> None:
        mappings = self._gpu_content_mappings
        allocation_states = self._gpu_allocation_states
        if mappings is None or allocation_states is None:
            return
        physical_slot = block.block_id
        allocation_generation = self._allocation_generations[physical_slot]
        key = (physical_slot, allocation_generation, content_handle)
        if key in mappings:
            return
        mapping = GPUContentMapping(
            content_handle=content_handle,
            physical_slot=physical_slot,
            allocation_generation=allocation_generation,
            group_idx=get_group_id(content_handle),
            mapped_at=time.monotonic(),
            map_reason=reason,
        )
        mappings[key] = mapping
        state = allocation_states.get((physical_slot, allocation_generation))
        if state is not None and state.allocation_event_id is not None:
            self._open_gpu_content_mapping(mapping, state)

    def _open_gpu_content_mapping(
        self,
        mapping: GPUContentMapping,
        state: GPUAllocationState,
    ) -> None:
        if mapping.map_event_id is not None:
            return
        producer = state.producer_binding
        if producer is None or state.allocation_event_id is None:
            raise ValueError("strict GPU mapping has no allocation parent")
        if producer.group_idx != mapping.group_idx:
            raise ValueError("GPU mapping group does not match its allocation")
        content_id = bytes(mapping.content_handle).hex()
        mapping_generations = self._mapping_generations
        if mapping_generations is None:
            raise RuntimeError("GPU lifecycle mapping ledger is disabled")
        mapping_key = (
            mapping.physical_slot,
            mapping.allocation_generation,
            mapping.content_handle,
        )
        mapping_generation = mapping_generations.get(mapping_key, 0) + 1
        mapping_generations[mapping_key] = mapping_generation
        prefix = self._gpu_allocation_prefix(
            producer.owner_snapshot,
            mapping.physical_slot,
            mapping.allocation_generation,
            mapping.group_idx,
        )
        mapping_id = f"{prefix}:mapping:{content_id}:generation:{mapping_generation}"
        map_event_id = f"{mapping_id}:map:completed"
        mapping.mapping_id = mapping_id
        mapping.map_event_id = map_event_id
        self._append_gpu_lifecycle_record(
            event="mapping_opened",
            action="map",
            status="completed",
            reason=mapping.map_reason,
            timestamp=mapping.mapped_at,
            physical_slot=mapping.physical_slot,
            allocation_generation=mapping.allocation_generation,
            operation_id=f"{mapping_id}:map",
            event_id=map_event_id,
            parent_event_id=state.allocation_event_id,
            owner_snapshot=producer.owner_snapshot,
            group_idx=mapping.group_idx,
            content_handles=(mapping.content_handle,),
            mapping_id=mapping_id,
            content_handle=mapping.content_handle,
        )

    def _close_gpu_content_mapping(
        self,
        physical_slot: int,
        allocation_generation: int,
        content_handle: BlockHashWithGroupId,
        *,
        reason: str,
        timestamp: float,
    ) -> None:
        mappings = self._gpu_content_mappings
        if mappings is None:
            return
        mapping = mappings.pop(
            (physical_slot, allocation_generation, content_handle), None
        )
        if mapping is None or mapping.map_event_id is None:
            return
        if mapping.mapping_id is None:
            raise ValueError("strict GPU mapping has no mapping ID")
        allocation_states = self._gpu_allocation_states
        if allocation_states is None:
            raise RuntimeError("GPU lifecycle allocation ledger is disabled")
        state = allocation_states.get((physical_slot, allocation_generation))
        if state is None or state.producer_binding is None:
            raise ValueError("strict GPU mapping lost allocation producer")
        event_id = f"{mapping.mapping_id}:unmap:completed"
        self._append_gpu_lifecycle_record(
            event="mapping_closed",
            action="unmap",
            status="completed",
            reason=reason,
            timestamp=timestamp,
            physical_slot=physical_slot,
            allocation_generation=allocation_generation,
            operation_id=f"{mapping.mapping_id}:unmap",
            event_id=event_id,
            parent_event_id=mapping.map_event_id,
            owner_snapshot=state.producer_binding.owner_snapshot,
            group_idx=mapping.group_idx,
            content_handles=(content_handle,),
            mapping_id=mapping.mapping_id,
            content_handle=content_handle,
        )

    def get_ttl_protections(self) -> tuple[TTLProtection, ...]:
        """Return active TTL protections without exposing mutable state."""

        self._expire_ttl_protections(time.monotonic())
        return tuple(self._ttl_protections.values())

    def _pop_ttl_aware_free_blocks(
        self,
        num_blocks: int,
        *,
        decision_now: float,
    ) -> tuple[list[KVCacheBlock], set[int]]:
        if not self.enable_caching or not self._ttl_protections:
            return self.free_block_queue.popleft_n(num_blocks), set()

        ret: list[KVCacheBlock] = []
        forced_block_ids: set[int] = set()
        curr_block = self.free_block_queue.fake_free_list_head.next_free_block
        while (
            len(ret) < num_blocks
            and curr_block is not None
            and curr_block is not self.free_block_queue.fake_free_list_tail
        ):
            next_block = curr_block.next_free_block
            if self._is_ttl_protected(curr_block, now=decision_now):
                self.ttl_retention_stats["skipped_evict_blocks"] += 1
            else:
                self.free_block_queue.remove(curr_block)
                ret.append(curr_block)
            curr_block = next_block

        if len(ret) < num_blocks:
            forced_blocks = self.free_block_queue.popleft_n(num_blocks - len(ret))
            for block in forced_blocks:
                if self._is_ttl_protected(block, now=decision_now):
                    forced_block_ids.add(block.block_id)
            self.ttl_retention_stats["forced_evict_blocks"] += len(forced_block_ids)
            ret.extend(forced_blocks)
        return ret, forced_block_ids

    def _current_block_hashes(
        self, block: KVCacheBlock
    ) -> tuple[BlockHashWithGroupId, ...]:
        block_hashes: list[BlockHashWithGroupId] = []
        if block.block_hash is not None:
            block_hashes.append(block.block_hash)
        block_hashes.extend(self.cached_block_hashes_by_block.get(block.block_id, ()))
        return tuple(dict.fromkeys(block_hashes))

    def _is_ttl_protected(
        self,
        block: KVCacheBlock,
        *,
        now: float | None = None,
    ) -> bool:
        block_hashes = set(self._current_block_hashes(block))
        if not block_hashes:
            return False
        block_id = block.block_id
        generation = self._allocation_generations[block_id]
        if now is None:
            now = time.monotonic()
        self._expire_ttl_protections(
            now,
            physical_slot=block_id,
            content_handles=block_hashes,
        )
        return any(
            protection.physical_slot == block_id
            and protection.allocation_generation == generation
            and protection.content_handle in block_hashes
            for protection in self._ttl_protections.values()
        )

    def _is_ttl_hash_protected(
        self,
        block_hash: BlockHashWithGroupId,
        *,
        now: float | None = None,
    ) -> bool:
        self._expire_ttl_protections(
            time.monotonic() if now is None else now,
            content_handles={block_hash},
        )
        return any(
            protection.content_handle == block_hash
            for protection in self._ttl_protections.values()
        )

    def _maybe_register_ttl_protection(
        self,
        *,
        request: Request,
        block: KVCacheBlock,
        logical_block_id: int,
        block_hash_with_group_id: BlockHashWithGroupId,
    ) -> None:
        now = time.monotonic()
        if self._is_workflow_terminal(request):
            self._detach_terminal_ttl_protections(request, now)
            return
        policy = self._ttl_policy_for_block(request, logical_block_id)
        if not isinstance(policy, tuple):
            return
        duration, segment_id, policy_reason = policy
        self._upsert_ttl_protection(
            request=request,
            block=block,
            logical_block_id=logical_block_id,
            block_hash_with_group_id=block_hash_with_group_id,
            duration=duration,
            segment_id=segment_id,
            policy_reason=policy_reason,
            now=now,
            refresh=False,
        )

    def refresh_ttl_protection(
        self,
        request: Request,
        grouped_blocks: tuple[list[KVCacheBlock], ...],
        allocation_bindings: Sequence[GPUAllocationBinding] = (),
    ) -> None:
        """Start request TTLs when its blocks become eviction candidates."""

        now = time.monotonic()
        if self._is_workflow_terminal(request):
            self._detach_terminal_ttl_protections(request, now)
            return
        binding_overrides = (
            {
                (
                    binding.physical_slot,
                    binding.allocation_generation,
                    binding.group_idx,
                ): binding
                for binding in allocation_bindings
            }
            if allocation_bindings
            else None
        )
        for blocks in grouped_blocks:
            for logical_block_id, block in enumerate(blocks):
                policy = self._ttl_policy_for_block(request, logical_block_id)
                if not isinstance(policy, tuple):
                    continue
                duration, segment_id, policy_reason = policy
                for block_hash in self._current_block_hashes(block):
                    self._upsert_ttl_protection(
                        request=request,
                        block=block,
                        logical_block_id=logical_block_id,
                        block_hash_with_group_id=block_hash,
                        duration=duration,
                        segment_id=segment_id,
                        policy_reason=policy_reason,
                        now=now,
                        refresh=True,
                        binding_overrides=binding_overrides,
                    )

    def get_ttl_retention_snapshot(self) -> dict[str, int]:
        """Return counters after lazily expiring elapsed protections."""

        self._expire_ttl_protections(time.monotonic())
        return {
            **self.ttl_retention_stats,
            "active_protected_hashes": len(self.ttl_protected_block_hashes),
            "active_protections": len(self._ttl_protections),
        }

    def _reserve_hard_kv_lease_events(
        self,
        count: int,
        *,
        terminal_reservations: int = 0,
    ) -> None:
        if count < 0 or terminal_reservations < 0:
            raise ValueError("hard KV lease event reservation cannot be negative")
        retained = len(self._hard_kv_lease_events)
        reserved = self._hard_kv_lease_terminal_event_reservations
        if (
            retained + reserved + count + terminal_reservations
            > self._hard_kv_lease_event_limit
        ):
            raise RuntimeError(
                "hard KV lease event buffer is full; drain events before "
                f"continuing (retained={retained}, reserved={reserved}, "
                f"requested={count}, requested_terminal_reservations="
                f"{terminal_reservations}, "
                f"limit={self._hard_kv_lease_event_limit})"
            )

    def _append_hard_kv_lease_event(
        self,
        *,
        lease: HardKVLease,
        block_ref: HardKVLeaseBlock,
        event_type: Literal["acquired", "renewed", "terminal"],
        timestamp: float,
        reason: str,
        operation_id: str,
        parent_event_id: str | None,
        aggregate_event_id: str,
        terminal_status: Literal["completed", "cancelled"] | None = None,
        set_marginal_reclaimable_blocks: int | None = None,
        free_blocks_before: int | None = None,
        free_blocks_after: int | None = None,
        observed_free_delta: int | None = None,
    ) -> None:
        if len(self._hard_kv_lease_events) >= self._hard_kv_lease_event_limit:
            raise RuntimeError("hard KV lease event buffer reservation was lost")
        self._hard_kv_lease_event_sequence += 1
        event_id = (
            f"hard-kv-event:{self._hard_kv_lease_epoch}:"
            f"{self._hard_kv_lease_event_sequence}"
        )
        lineage = lease.lineage
        self._hard_kv_lease_events.append(
            HardKVLeaseEvent(
                schema="hard_kv_lease_event_v1",
                event_id=event_id,
                event_type=event_type,
                timestamp=timestamp,
                lease_id=lease.lease_id,
                owner_request_id=lease.owner_request_id,
                workflow_id=lineage.workflow_id if lineage is not None else None,
                source_turn_index=(
                    lineage.source_turn_index if lineage is not None else None
                ),
                expected_child_turn_index=(
                    lineage.expected_child_turn_index if lineage is not None else None
                ),
                run_id=lineage.run_id if lineage is not None else None,
                phase=lineage.phase if lineage is not None else None,
                trace_id=lineage.trace_id if lineage is not None else None,
                trace_file=lineage.trace_file if lineage is not None else None,
                operation_id=operation_id,
                parent_event_id=parent_event_id,
                aggregate_event_id=aggregate_event_id,
                aggregate_scope="lease_set",
                physical_slot=block_ref.physical_slot,
                allocation_generation=block_ref.allocation_generation,
                content_handles=block_ref.content_handles,
                acquired_at=lease.acquired_at,
                deadline=lease.deadline,
                terminal_status=terminal_status,
                reason=reason,
                set_marginal_reclaimable_blocks=(set_marginal_reclaimable_blocks),
                free_blocks_before=free_blocks_before,
                free_blocks_after=free_blocks_after,
                observed_free_delta=observed_free_delta,
            )
        )

    def take_hard_kv_lease_events(self) -> tuple[HardKVLeaseEvent, ...]:
        """Drain retained hard-lease events in canonical append order."""

        events = tuple(self._hard_kv_lease_events)
        self._hard_kv_lease_events.clear()
        return events

    def get_hard_kv_lease_tombstones(
        self,
    ) -> tuple[HardKVLeaseTombstone, ...]:
        """Return the bounded terminal replay window in terminal order."""

        return tuple(self._hard_kv_lease_tombstones.values())

    def _parse_hard_kv_lease_id(self, lease_id: str) -> int:
        parts = lease_id.split(":") if isinstance(lease_id, str) else ()
        if len(parts) != 3 or parts[0] != "hard-kv":
            raise KeyError(f"malformed hard KV lease ID: {lease_id!r}")
        if parts[1] != self._hard_kv_lease_epoch:
            raise KeyError(f"hard KV lease ID belongs to another pool: {lease_id!r}")
        try:
            sequence = int(parts[2])
        except ValueError as exc:
            raise KeyError(f"malformed hard KV lease ID: {lease_id!r}") from exc
        if sequence <= 0 or str(sequence) != parts[2]:
            raise KeyError(f"malformed hard KV lease ID: {lease_id!r}")
        if sequence > self._hard_kv_lease_issued_through:
            raise KeyError(f"future hard KV lease ID: {lease_id!r}")
        return sequence

    def _record_hard_kv_lease_tombstone(
        self,
        lease: HardKVLease,
        *,
        terminal_at: float,
        terminal_status: Literal["completed", "cancelled"],
        reason: str,
    ) -> None:
        self._hard_kv_lease_tombstones[lease.lease_id] = HardKVLeaseTombstone(
            lease_id=lease.lease_id,
            owner_request_id=lease.owner_request_id,
            terminal_at=terminal_at,
            terminal_status=terminal_status,
            reason=reason,
        )
        while len(self._hard_kv_lease_tombstones) > self._hard_kv_lease_tombstone_limit:
            self._hard_kv_lease_tombstones.popitem(last=False)
            self.hard_kv_lease_stats["terminal_compactions"] += 1

    def acquire_hard_kv_lease(
        self,
        owner_request_id: str,
        blocks: Iterable[KVCacheBlock],
        *,
        max_hold_ms: float,
        now: float | None = None,
        reason: str = "hard_lease_acquired",
        lineage: HardKVLeaseLineage | None = None,
    ) -> HardKVLease:
        """Acquire one bounded physical reference per unique cached block."""

        if not owner_request_id:
            raise ValueError("hard KV lease requires an owner request ID")
        if not reason:
            raise ValueError("hard KV lease acquisition requires a reason")
        if lineage is not None:
            required_text = {
                "workflow_id": lineage.workflow_id,
                "run_id": lineage.run_id,
                "phase": lineage.phase,
                "trace_id": lineage.trace_id,
                "trace_file": lineage.trace_file,
                "operation_id": lineage.operation_id,
            }
            missing = [name for name, value in required_text.items() if not value]
            if missing:
                raise ValueError(f"hard KV lease lineage has empty fields: {missing}")
            if (
                isinstance(lineage.source_turn_index, bool)
                or not isinstance(lineage.source_turn_index, int)
                or lineage.source_turn_index < 0
                or isinstance(lineage.expected_child_turn_index, bool)
                or not isinstance(lineage.expected_child_turn_index, int)
                or lineage.expected_child_turn_index != lineage.source_turn_index + 1
            ):
                raise ValueError(
                    "hard KV lease lineage requires one non-negative adjacent turn"
                )
        if max_hold_ms <= 0 or not math.isfinite(max_hold_ms):
            raise ValueError("hard KV lease max_hold_ms must be finite and positive")
        if now is None:
            now = time.monotonic()
        if not math.isfinite(now):
            raise ValueError("hard KV lease acquisition time must be finite")
        deadline = now + max_hold_ms / 1000.0
        if not math.isfinite(deadline):
            raise ValueError("hard KV lease deadline must be finite")

        unique_blocks: dict[int, KVCacheBlock] = {}
        lease_blocks: list[HardKVLeaseBlock] = []
        for block in blocks:
            block_id = block.block_id
            if block.is_null:
                raise ValueError("hard KV lease cannot reference the null block")
            if block_id < 0 or block_id >= len(self.blocks):
                raise ValueError(f"hard KV lease has invalid block ID {block_id}")
            if self.blocks[block_id] is not block:
                raise ValueError(
                    f"hard KV lease block {block_id} does not belong to this pool"
                )
            generation = self._allocation_generations[block_id]
            if generation <= 0:
                raise ValueError(
                    f"hard KV lease block {block_id} has no live allocation generation"
                )
            content_handles = tuple(sorted(self._current_block_hashes(block), key=repr))
            if not content_handles:
                raise ValueError(
                    f"hard KV lease block {block_id} has no reusable cached content"
                )
            active_hard_refs = len(
                self._hard_kv_lease_refs.get((block_id, generation), ())
            )
            if block.ref_cnt <= active_hard_refs:
                raise ValueError(
                    f"hard KV lease block {block_id} has no active request reference "
                    f"outside {active_hard_refs} hard lease references"
                )
            if block.prev_free_block is not None or block.next_free_block is not None:
                raise RuntimeError(
                    f"active hard KV lease block {block_id} remains in the free queue"
                )
            if block_id in unique_blocks:
                continue
            unique_blocks[block_id] = block
            lease_blocks.append(
                HardKVLeaseBlock(
                    physical_slot=block_id,
                    allocation_generation=generation,
                    content_handles=content_handles,
                )
            )

        if not lease_blocks:
            raise ValueError("hard KV lease requires at least one eligible block")

        if len(self._hard_kv_leases) >= self._hard_kv_lease_active_limit:
            raise RuntimeError(
                "hard KV lease active-handle limit reached; close a lease "
                "before acquiring another"
            )
        self._reserve_hard_kv_lease_events(
            len(lease_blocks),
            terminal_reservations=len(lease_blocks),
        )
        lease_sequence = self._hard_kv_lease_issued_through + 1
        lease_id = f"hard-kv:{self._hard_kv_lease_epoch}:{lease_sequence}"

        self._acquire_block_refs(
            list(unique_blocks.values()),
            record_access=False,
        )
        lease = HardKVLease(
            lease_id=lease_id,
            owner_request_id=owner_request_id,
            acquired_at=now,
            deadline=deadline,
            blocks=tuple(lease_blocks),
            lineage=lineage,
        )
        self._hard_kv_lease_issued_through = lease_sequence
        self._hard_kv_leases[lease_id] = lease
        for block_ref in lease.blocks:
            key = (
                block_ref.physical_slot,
                block_ref.allocation_generation,
            )
            self._hard_kv_lease_refs.setdefault(key, set()).add(lease_id)
            self._append_hard_kv_lease_event(
                lease=lease,
                block_ref=block_ref,
                event_type="acquired",
                timestamp=now,
                reason=reason,
                operation_id=(
                    lineage.operation_id if lineage is not None else lease.lease_id
                ),
                parent_event_id=(
                    lineage.parent_event_id if lineage is not None else None
                ),
                aggregate_event_id=(
                    lineage.operation_id if lineage is not None else lease.lease_id
                ),
            )
        self._hard_kv_lease_terminal_event_reservations += len(lease.blocks)
        self.hard_kv_lease_stats["acquired_leases"] += 1
        self.hard_kv_lease_stats["acquired_references"] += len(lease.blocks)
        return lease

    def get_hard_kv_leases(
        self,
        owner_request_id: str | None = None,
    ) -> tuple[HardKVLease, ...]:
        """Return an immutable snapshot of active hard leases."""

        leases = self._hard_kv_leases.values()
        if owner_request_id is not None:
            leases = (
                lease for lease in leases if lease.owner_request_id == owner_request_id
            )
        return tuple(sorted(leases, key=lambda lease: lease.lease_id))

    def _preflight_hard_kv_lease_refs(
        self,
        leases: Sequence[HardKVLease],
    ) -> dict[tuple[int, int], int]:
        selected_refs: dict[tuple[int, int], int] = {}
        for lease in leases:
            for block_ref in lease.blocks:
                key = (
                    block_ref.physical_slot,
                    block_ref.allocation_generation,
                )
                current_generation = self._allocation_generations[
                    block_ref.physical_slot
                ]
                if current_generation != block_ref.allocation_generation:
                    raise RuntimeError(
                        "hard KV lease generation mismatch for "
                        f"slot {block_ref.physical_slot}: recorded "
                        f"{block_ref.allocation_generation}, current "
                        f"{current_generation}"
                    )
                lease_ids = self._hard_kv_lease_refs.get(key)
                if lease_ids is None or lease.lease_id not in lease_ids:
                    raise RuntimeError(
                        f"hard KV lease {lease.lease_id} lost ownership of {key}"
                    )
                selected_refs[key] = selected_refs.get(key, 0) + 1

        expected_refs: dict[tuple[int, int], set[str]] = {}
        for active_lease in self._hard_kv_leases.values():
            for block_ref in active_lease.blocks:
                key = (
                    block_ref.physical_slot,
                    block_ref.allocation_generation,
                )
                expected_refs.setdefault(key, set()).add(active_lease.lease_id)

        for (physical_slot, generation), num_selected_refs in selected_refs.items():
            key = (physical_slot, generation)
            ledger_refs = self._hard_kv_lease_refs.get(key, set())
            if ledger_refs != expected_refs.get(key, set()):
                raise RuntimeError(
                    "hard KV lease ownership index mismatch for "
                    f"slot {physical_slot}, generation {generation}"
                )
            block = self.blocks[physical_slot]
            if block.prev_free_block is not None or block.next_free_block is not None:
                raise RuntimeError(
                    "active hard KV lease block remains in the free queue for "
                    f"slot {physical_slot}, generation {generation}"
                )
            ref_cnt = block.ref_cnt
            if ref_cnt < len(ledger_refs):
                raise RuntimeError(
                    "hard KV lease reference ledger exceeds runtime references for "
                    f"slot {physical_slot}, generation {generation}: "
                    f"leased={len(ledger_refs)}, ref_cnt={ref_cnt}"
                )
            if num_selected_refs > len(ledger_refs):
                raise RuntimeError(
                    "selected hard KV lease references exceed ownership index for "
                    f"slot {physical_slot}, generation {generation}"
                )
        return selected_refs

    def _preflight_hard_kv_lease_terminal_events(
        self,
        leases: Sequence[HardKVLease],
    ) -> int:
        terminal_event_count = sum(len(lease.blocks) for lease in leases)
        if terminal_event_count > self._hard_kv_lease_terminal_event_reservations:
            raise RuntimeError(
                "hard KV lease terminal event reservation ledger is incomplete"
            )
        if (
            len(self._hard_kv_lease_events) + terminal_event_count
            > self._hard_kv_lease_event_limit
        ):
            raise RuntimeError(
                "hard KV lease terminal event reservation cannot be honored"
            )
        return terminal_event_count

    def get_hard_kv_lease_counterfactual(
        self,
        lease_ids: Iterable[str],
    ) -> HardKVLeaseCounterfactual:
        """Compute set-marginal free capacity without mutating lease state."""

        requested_ids = tuple(dict.fromkeys(lease_ids))
        missing = [
            lease_id
            for lease_id in requested_ids
            if lease_id not in self._hard_kv_leases
        ]
        if missing:
            raise KeyError(f"inactive hard KV lease IDs: {missing}")
        leases = [self._hard_kv_leases[lease_id] for lease_id in requested_ids]
        selected_refs = self._preflight_hard_kv_lease_refs(leases)
        marginal_reclaimable_generations = tuple(
            sorted(
                generation_key
                for generation_key, num_selected_refs in selected_refs.items()
                if self.blocks[generation_key[0]].ref_cnt == num_selected_refs
            )
        )
        marginal_reclaimable_blocks = len(marginal_reclaimable_generations)
        free_blocks = self.free_block_queue.num_free_blocks
        return HardKVLeaseCounterfactual(
            lease_ids=requested_ids,
            referenced_blocks=len(selected_refs),
            marginal_reclaimable_blocks=marginal_reclaimable_blocks,
            marginal_reclaimable_generations=(marginal_reclaimable_generations),
            free_blocks=free_blocks,
            counterfactual_free_blocks=free_blocks + marginal_reclaimable_blocks,
        )

    def release_hard_kv_leases(
        self,
        lease_ids: Iterable[str],
        *,
        reason: str,
        now: float | None = None,
    ) -> HardKVLeaseRelease:
        """Atomically release active leases after a complete ownership preflight."""

        if not reason:
            raise ValueError("hard KV lease release requires a reason")
        if now is None:
            now = time.monotonic()
        if not math.isfinite(now):
            raise ValueError("hard KV lease release time must be finite")
        requested_ids = tuple(dict.fromkeys(lease_ids))
        for lease_id in requested_ids:
            self._parse_hard_kv_lease_id(lease_id)

        leases = []
        already_terminal: list[str] = []
        terminal_compacted: list[str] = []
        for lease_id in requested_ids:
            lease = self._hard_kv_leases.get(lease_id)
            if lease is not None:
                leases.append(lease)
            elif lease_id in self._hard_kv_lease_tombstones:
                already_terminal.append(lease_id)
            else:
                terminal_compacted.append(lease_id)

        if any(now < lease.acquired_at for lease in leases):
            raise ValueError("hard KV lease release time precedes acquisition")

        selected_refs = self._preflight_hard_kv_lease_refs(leases)
        marginal_reclaimable_blocks = sum(
            self.blocks[physical_slot].ref_cnt == num_selected_refs
            for (physical_slot, _), num_selected_refs in selected_refs.items()
        )
        terminal_event_count = self._preflight_hard_kv_lease_terminal_events(leases)
        free_blocks_before = self.free_block_queue.num_free_blocks

        blocks_to_release = [
            self.blocks[block_ref.physical_slot]
            for lease in leases
            for block_ref in lease.blocks
        ]
        self.free_blocks(reversed(blocks_to_release))

        for lease in leases:
            for block_ref in lease.blocks:
                key = (
                    block_ref.physical_slot,
                    block_ref.allocation_generation,
                )
                lease_refs = self._hard_kv_lease_refs[key]
                lease_refs.remove(lease.lease_id)
                if not lease_refs:
                    self._hard_kv_lease_refs.pop(key)
            self._hard_kv_leases.pop(lease.lease_id)

        free_blocks_after = self.free_block_queue.num_free_blocks
        observed_delta = free_blocks_after - free_blocks_before
        if observed_delta != marginal_reclaimable_blocks:
            raise RuntimeError(
                "hard KV lease release free-block delta mismatch: "
                f"expected {marginal_reclaimable_blocks}, observed {observed_delta}"
            )

        terminal_status: Literal["completed", "cancelled"] = (
            "completed" if reason == "deadline_expired" else "cancelled"
        )
        terminal_operation_id = (
            f"hard-kv-terminal:{self._hard_kv_lease_epoch}:"
            f"{self._hard_kv_lease_event_sequence + 1}"
        )
        for lease in leases:
            self._record_hard_kv_lease_tombstone(
                lease,
                terminal_at=now,
                terminal_status=terminal_status,
                reason=reason,
            )
            for block_ref in lease.blocks:
                self._append_hard_kv_lease_event(
                    lease=lease,
                    block_ref=block_ref,
                    event_type="terminal",
                    timestamp=now,
                    reason=reason,
                    operation_id=terminal_operation_id,
                    parent_event_id=(
                        lease.lineage.operation_id
                        if lease.lineage is not None
                        else lease.lease_id
                    ),
                    aggregate_event_id=terminal_operation_id,
                    terminal_status=terminal_status,
                    set_marginal_reclaimable_blocks=(marginal_reclaimable_blocks),
                    free_blocks_before=free_blocks_before,
                    free_blocks_after=free_blocks_after,
                    observed_free_delta=observed_delta,
                )
        self._hard_kv_lease_terminal_event_reservations -= terminal_event_count

        released_references = len(blocks_to_release)
        self.hard_kv_lease_stats["released_leases"] += len(leases)
        self.hard_kv_lease_stats["released_references"] += released_references
        self.hard_kv_lease_stats["reclaimed_blocks"] += observed_delta
        if reason == "deadline_expired":
            self.hard_kv_lease_stats["expired_leases"] += len(leases)
        return HardKVLeaseRelease(
            requested_lease_ids=requested_ids,
            released_lease_ids=tuple(lease.lease_id for lease in leases),
            already_terminal_lease_ids=tuple(already_terminal),
            terminal_compacted_lease_ids=tuple(terminal_compacted),
            released_references=released_references,
            marginal_reclaimable_blocks=marginal_reclaimable_blocks,
            free_blocks_before=free_blocks_before,
            free_blocks_after=free_blocks_after,
            reason=reason,
        )

    def release_hard_kv_lease(
        self,
        lease_id: str,
        *,
        reason: str,
        now: float | None = None,
    ) -> HardKVLeaseRelease:
        """Release one hard lease with idempotent terminal handling."""

        return self.release_hard_kv_leases(
            (lease_id,),
            reason=reason,
            now=now,
        )

    def release_hard_kv_leases_for_owner(
        self,
        owner_request_id: str,
        *,
        reason: str,
        now: float | None = None,
    ) -> HardKVLeaseRelease:
        """Release every active hard lease registered to one owner."""

        lease_ids = tuple(
            lease.lease_id for lease in self.get_hard_kv_leases(owner_request_id)
        )
        return self.release_hard_kv_leases(lease_ids, reason=reason, now=now)

    def _release_hard_kv_leases_for_block(
        self,
        block: KVCacheBlock,
        *,
        reason: str,
        now: float | None = None,
    ) -> HardKVLeaseRelease | None:
        generation = self._allocation_generations[block.block_id]
        lease_ids = tuple(
            sorted(self._hard_kv_lease_refs.get((block.block_id, generation), ()))
        )
        if not lease_ids:
            return None
        return self.release_hard_kv_leases(lease_ids, reason=reason, now=now)

    def renew_hard_kv_leases_for_owner(
        self,
        owner_request_id: str,
        *,
        max_hold_ms: float,
        now: float | None = None,
        reason: str = "arrival_renewed",
    ) -> tuple[HardKVLease, ...]:
        """Renew every on-time active lease for an arriving continuation."""

        if not owner_request_id:
            raise ValueError("hard KV lease renewal requires an owner request ID")
        if max_hold_ms <= 0 or not math.isfinite(max_hold_ms):
            raise ValueError(
                "hard KV lease renewal max_hold_ms must be finite and positive"
            )
        if not reason:
            raise ValueError("hard KV lease renewal requires a reason")
        if now is None:
            now = time.monotonic()
        if not math.isfinite(now):
            raise ValueError("hard KV lease renewal time must be finite")
        deadline = now + max_hold_ms / 1000.0
        if not math.isfinite(deadline):
            raise ValueError("hard KV lease renewal deadline must be finite")

        leases = list(self.get_hard_kv_leases(owner_request_id))
        if not leases:
            return ()
        expired_ids = [lease.lease_id for lease in leases if lease.deadline <= now]
        if expired_ids:
            raise RuntimeError(
                f"expired hard KV leases must be closed before renewal: {expired_ids}"
            )
        if any(now < lease.acquired_at for lease in leases):
            raise ValueError("hard KV lease renewal time precedes acquisition")
        leases = [lease for lease in leases if lease.renewed_at is None]
        if not leases:
            return ()
        self._preflight_hard_kv_lease_refs(leases)
        self._reserve_hard_kv_lease_events(sum(len(lease.blocks) for lease in leases))

        renewed: list[HardKVLease] = []
        renewal_operation_id = (
            f"hard-kv-renew:{self._hard_kv_lease_epoch}:"
            f"{self._hard_kv_lease_event_sequence + 1}"
        )
        for lease in leases:
            renewed_lease = replace(lease, deadline=deadline, renewed_at=now)
            self._hard_kv_leases[lease.lease_id] = renewed_lease
            renewed.append(renewed_lease)
            for block_ref in renewed_lease.blocks:
                self._append_hard_kv_lease_event(
                    lease=renewed_lease,
                    block_ref=block_ref,
                    event_type="renewed",
                    timestamp=now,
                    reason=reason,
                    operation_id=renewal_operation_id,
                    parent_event_id=(
                        lease.lineage.operation_id
                        if lease.lineage is not None
                        else lease.lease_id
                    ),
                    aggregate_event_id=renewal_operation_id,
                )
        self.hard_kv_lease_stats["renewed_leases"] += len(renewed)
        self.hard_kv_lease_stats["renewed_references"] += sum(
            len(lease.blocks) for lease in renewed
        )
        return tuple(renewed)

    def expire_hard_kv_leases(
        self,
        now: float | None = None,
    ) -> HardKVLeaseRelease | None:
        """Release every hard lease whose bounded deadline has elapsed."""

        if now is None:
            now = time.monotonic()
        if not math.isfinite(now):
            raise ValueError("hard KV lease expiry time must be finite")
        if any(now < lease.acquired_at for lease in self._hard_kv_leases.values()):
            raise ValueError("hard KV lease expiry time precedes acquisition")
        if not self._hard_kv_leases:
            return None
        expired_ids = tuple(
            lease.lease_id
            for lease in self._hard_kv_leases.values()
            if lease.deadline <= now
        )
        if not expired_ids:
            return None
        return self.release_hard_kv_leases(
            expired_ids,
            reason="deadline_expired",
            now=now,
        )

    def claim_ttl_protections_for_arrival(
        self,
        owner_request_id: str,
        *,
        max_hold_ms: float,
        now: float | None = None,
    ) -> int:
        """Keep an on-time continuation's parent blocks until admission.

        This experimental bridge is limited to non-strict lifecycle owners.
        The bounded deadline prevents an abandoned continuation from creating
        an indefinite GPU pin.
        """

        if not owner_request_id:
            raise ValueError("arrival claim requires an owner request ID")
        if max_hold_ms <= 0:
            raise ValueError("arrival claim max_hold_ms must be positive")
        if now is None:
            now = time.monotonic()
        self._expire_ttl_protections(now)
        matched = [
            (key, protection)
            for key, protection in self._ttl_protections.items()
            if protection.owner_snapshot.request_id == owner_request_id
        ]
        if any(
            protection.owner_snapshot.offload_lifecycle_accounting
            for _, protection in matched
        ):
            raise ValueError(
                "arrival claim is not implemented for strict GPU lifecycle owners"
            )
        claim_deadline = now + max_hold_ms / 1000.0
        for key, protection in matched:
            self._ttl_protections[key] = replace(
                protection,
                registered_at=now,
                deadline=claim_deadline,
                policy_reason="arrival_claim",
            )
        if matched:
            self.ttl_retention_stats["arrival_claimed_blocks"] += len(matched)
            self._sync_legacy_ttl_hash_view()
        return len(matched)

    def release_ttl_arrival_claim(
        self,
        owner_request_id: str,
        *,
        reason: str = "arrival_admitted",
        now: float | None = None,
    ) -> int:
        """Release blocks claimed by a continuation after admission."""

        if now is None:
            now = time.monotonic()
        matched_keys = [
            key
            for key, protection in self._ttl_protections.items()
            if protection.owner_snapshot.request_id == owner_request_id
            and protection.policy_reason == "arrival_claim"
        ]
        for key in matched_keys:
            protection = self._ttl_protections.pop(key)
            self._emit_ttl_terminal(
                protection,
                status="completed",
                reason=reason,
                now=now,
                release_retention=True,
            )
        if matched_keys:
            self.ttl_retention_stats["arrival_claim_released_blocks"] += len(
                matched_keys
            )
            self._sync_legacy_ttl_hash_view()
        return len(matched_keys)

    def release_ttl_protections_for_owner(
        self,
        owner_request_id: str,
        *,
        reason: str,
        now: float | None = None,
    ) -> int:
        """Release every active soft TTL protection for one exact owner."""

        if not owner_request_id:
            raise ValueError("TTL owner release requires an owner request ID")
        if not reason:
            raise ValueError("TTL owner release requires a reason")
        if now is None:
            now = time.monotonic()
        self._expire_ttl_protections(now)
        matched_keys = [
            key
            for key, protection in self._ttl_protections.items()
            if protection.owner_snapshot.request_id == owner_request_id
        ]
        for key in matched_keys:
            protection = self._ttl_protections.pop(key)
            self._emit_ttl_terminal(
                protection,
                status="completed",
                reason=reason,
                now=now,
                release_retention=True,
            )
        if matched_keys:
            self.ttl_retention_stats["owner_released_protections"] += len(
                matched_keys
            )
            self._sync_legacy_ttl_hash_view()
        return len(matched_keys)

    def _upsert_ttl_protection(
        self,
        *,
        request: Request,
        block: KVCacheBlock,
        logical_block_id: int,
        block_hash_with_group_id: BlockHashWithGroupId,
        duration: float | None,
        segment_id: str | None,
        policy_reason: str,
        now: float,
        refresh: bool,
        binding_overrides: Mapping[tuple[int, int, int], GPUAllocationBinding]
        | None = None,
    ) -> None:
        merge_indefinite_owner = (
            duration is None and not self.enable_gpu_lifecycle_records
        )
        block_id = block.block_id
        generation = self._allocation_generations[block_id]
        request_owner = self._snapshot_ttl_owner(request)
        allocation_binding = self._find_request_binding(
            request_owner.request_id,
            block_id,
            generation,
            get_group_id(block_hash_with_group_id),
        )
        if allocation_binding is None and binding_overrides is not None:
            allocation_binding = binding_overrides.get(
                (
                    block_id,
                    generation,
                    get_group_id(block_hash_with_group_id),
                )
            )
            if (
                allocation_binding is not None
                and allocation_binding.owner_snapshot.request_id
                != request_owner.request_id
            ):
                raise ValueError("deferred GPU binding belongs to another request")
        owner_snapshot = (
            self._merged_ttl_owner(request_owner)
            if merge_indefinite_owner
            else (
                allocation_binding.owner_snapshot
                if allocation_binding is not None
                else request_owner
            )
        )
        protection_segment_id = None if merge_indefinite_owner else segment_id
        self._expire_ttl_protections(
            now,
            physical_slot=block_id,
            content_handles={block_hash_with_group_id},
        )
        key = (
            block_id,
            generation,
            block_hash_with_group_id,
            owner_snapshot,
            logical_block_id,
            protection_segment_id,
        )
        previous = self._ttl_protections.get(key)
        if previous is not None and not refresh:
            return
        if previous is not None:
            self._ttl_protections.pop(key)
            self._emit_ttl_terminal(
                previous,
                status="cancelled",
                reason="ttl_refresh",
                now=now,
                release_retention=False,
            )
        deadline = None if duration is None else now + duration / 1000.0
        retention_binding = (
            previous.retention_binding
            if previous is not None
            else self._ensure_retention_binding(
                allocation_binding,
                reason=policy_reason,
                timestamp=now,
            )
        )
        lease_generation = 0
        lease_id = None
        lease_event_id = None
        if (
            self.enable_gpu_lifecycle_records
            and owner_snapshot.offload_lifecycle_accounting
        ):
            if allocation_binding is None or allocation_binding.binding_id is None:
                raise ValueError("strict GPU TTL requires a live request binding")
            if retention_binding is None or retention_binding.binding_id is None:
                raise ValueError("strict GPU TTL requires a retention binding")
            lease_generations = self._lease_generations
            if lease_generations is None:
                raise RuntimeError("GPU lifecycle lease ledger is disabled")
            lease_key = (
                retention_binding.binding_id,
                block_hash_with_group_id,
                logical_block_id,
                protection_segment_id,
            )
            lease_generation = lease_generations.get(lease_key, 0) + 1
            lease_generations[lease_key] = lease_generation
            content_id = bytes(block_hash_with_group_id).hex()
            lease_id = (
                f"{retention_binding.binding_id}:lease:{logical_block_id}:"
                f"{protection_segment_id or 'none'}:{content_id}:"
                f"generation:{lease_generation}"
            )
            lease_event_id = f"{lease_id}:scheduled"
        protection = TTLProtection(
            content_handle=block_hash_with_group_id,
            physical_slot=block_id,
            allocation_generation=generation,
            owner_snapshot=owner_snapshot,
            logical_block_id=logical_block_id,
            segment_id=protection_segment_id,
            registered_at=now,
            deadline=deadline,
            policy_reason=policy_reason,
            allocation_binding=allocation_binding,
            retention_binding=retention_binding,
            lease_id=lease_id,
            lease_event_id=lease_event_id,
            lease_generation=lease_generation,
        )
        self._ttl_protections[key] = protection
        counter = "refreshed_blocks" if refresh else "registered_blocks"
        self.ttl_retention_stats[counter] += 1
        self._emit_ttl_scheduled(protection, refresh=refresh)
        self._sync_legacy_ttl_hash_view()

    def _ensure_retention_binding(
        self,
        allocation_binding: GPUAllocationBinding | None,
        *,
        reason: str,
        timestamp: float,
    ) -> GPUAllocationBinding | None:
        if allocation_binding is None or allocation_binding.binding_id is None:
            return None
        owner = allocation_binding.owner_snapshot
        self._validate_strict_gpu_owner(owner)
        retention_bindings = self._workflow_retention_bindings
        binding_generations = self._retention_binding_generations
        if retention_bindings is None or binding_generations is None:
            raise RuntimeError("GPU lifecycle retention ledger is disabled")
        key = (
            allocation_binding.physical_slot,
            allocation_binding.allocation_generation,
            allocation_binding.group_idx,
            owner.offload_run_id or "",
            owner.offload_phase or "",
            owner.workflow_id or "",
            owner.request_id or "",
        )
        existing = retention_bindings.get(key)
        if existing is not None:
            return existing
        generation = binding_generations.get(key, 0) + 1
        binding_generations[key] = generation
        base_id = self._gpu_binding_id(
            owner,
            allocation_binding.physical_slot,
            allocation_binding.allocation_generation,
            allocation_binding.group_idx,
            "workflow_retention",
        )
        binding_id = f"{base_id}:generation:{generation}"
        bind_event_id = f"{binding_id}:bind:completed"
        binding = GPUAllocationBinding(
            physical_slot=allocation_binding.physical_slot,
            allocation_generation=allocation_binding.allocation_generation,
            group_idx=allocation_binding.group_idx,
            owner_snapshot=owner,
            binding_kind="workflow_retention",
            binding_id=binding_id,
            bind_event_id=bind_event_id,
        )
        state = self._ensure_gpu_allocation_open(allocation_binding)
        assert state.allocation_event_id is not None
        retention_bindings[key] = binding
        self._append_gpu_lifecycle_record(
            event="retention_bound",
            action="bind",
            status="completed",
            reason=reason,
            timestamp=timestamp,
            physical_slot=binding.physical_slot,
            allocation_generation=binding.allocation_generation,
            operation_id=f"{binding_id}:bind",
            event_id=bind_event_id,
            parent_event_id=state.allocation_event_id,
            owner_snapshot=owner,
            group_idx=binding.group_idx,
            binding_kind="workflow_retention",
            binding_id=binding_id,
            bindings=(binding,),
        )
        return binding

    def _emit_ttl_scheduled(
        self,
        protection: TTLProtection,
        *,
        refresh: bool,
    ) -> None:
        binding = protection.retention_binding
        if binding is None or protection.lease_id is None:
            return
        if binding.bind_event_id is None or protection.lease_event_id is None:
            raise ValueError("strict GPU lease has incomplete parent lineage")
        self._append_gpu_lifecycle_record(
            event="ttl_refreshed" if refresh else "ttl_registered",
            action="lease",
            status="scheduled",
            reason=protection.policy_reason,
            timestamp=protection.registered_at,
            physical_slot=protection.physical_slot,
            allocation_generation=protection.allocation_generation,
            operation_id=protection.lease_id,
            event_id=protection.lease_event_id,
            parent_event_id=binding.bind_event_id,
            owner_snapshot=binding.owner_snapshot,
            group_idx=binding.group_idx,
            content_handles=(protection.content_handle,),
            protections=(protection,),
            bindings=(binding,),
            binding_kind="workflow_retention",
            binding_id=binding.binding_id,
            lease_id=protection.lease_id,
            registered_at=protection.registered_at,
            deadline=protection.deadline,
        )

    def _emit_ttl_terminal(
        self,
        protection: TTLProtection,
        *,
        status: Literal["completed", "failed", "cancelled"],
        reason: str,
        now: float,
        release_retention: bool,
    ) -> None:
        binding = protection.retention_binding
        if protection.lease_id is not None:
            if binding is None or binding.binding_id is None:
                raise ValueError("strict GPU lease lost its retention binding")
            if protection.lease_event_id is None:
                raise ValueError("strict GPU lease lost its scheduled event")
            self._append_gpu_lifecycle_record(
                event="ttl_expired" if status == "completed" else "ttl_cancelled",
                action="lease",
                status=status,
                reason=reason,
                timestamp=now,
                physical_slot=protection.physical_slot,
                allocation_generation=protection.allocation_generation,
                operation_id=protection.lease_id,
                event_id=f"{protection.lease_id}:{status}",
                parent_event_id=protection.lease_event_id,
                owner_snapshot=binding.owner_snapshot,
                group_idx=binding.group_idx,
                content_handles=(protection.content_handle,),
                protections=(protection,),
                bindings=(binding,),
                binding_kind="workflow_retention",
                binding_id=binding.binding_id,
                lease_id=protection.lease_id,
                observation_at=now,
            )
        if release_retention and binding is not None:
            self._release_unused_retention_binding(
                binding,
                reason=reason,
                timestamp=now,
            )

    def _release_unused_retention_binding(
        self,
        binding: GPUAllocationBinding,
        *,
        reason: str,
        timestamp: float,
    ) -> None:
        if any(
            protection.retention_binding == binding
            for protection in self._ttl_protections.values()
        ):
            return
        retention_bindings = self._workflow_retention_bindings
        if retention_bindings is None:
            raise RuntimeError("GPU lifecycle retention ledger is disabled")
        matched_keys = [
            key for key, candidate in retention_bindings.items() if candidate == binding
        ]
        if len(matched_keys) != 1:
            raise ValueError("strict GPU retention binding is missing or duplicated")
        retention_bindings.pop(matched_keys[0])
        self._release_gpu_binding(binding, reason=reason, timestamp=timestamp)

    @staticmethod
    def _merged_ttl_owner(owner: TTLOwnerSnapshot) -> TTLOwnerSnapshot:
        if owner.workflow_id is None and owner.offload_owner is None:
            return _MERGED_TTL_OWNER
        return TTLOwnerSnapshot(
            request_id=None,
            workflow_id=owner.workflow_id,
            offload_trace_id=None,
            offload_trace_file=None,
            offload_run_id=None,
            offload_phase=None,
            offload_owner=owner.offload_owner,
            ownership_epoch=None,
            stream_prefill_session_id=None,
            offload_lifecycle_accounting=False,
        )

    def _find_request_binding(
        self,
        request_id: str | None,
        physical_slot: int,
        allocation_generation: int,
        group_idx: int,
    ) -> GPUAllocationBinding | None:
        if request_id is None or self._request_allocation_bindings is None:
            return None
        return self._request_allocation_bindings.get(request_id, {}).get(
            (physical_slot, allocation_generation, group_idx)
        )

    @staticmethod
    def _is_workflow_terminal(request: Request) -> bool:
        params = getattr(request, "kv_transfer_params", None)
        return (
            isinstance(params, dict) and params.get("offload_workflow_terminal") is True
        )

    def _detach_terminal_ttl_protections(
        self,
        request: Request,
        now: float,
    ) -> None:
        terminal_owner = self._snapshot_ttl_owner(request)

        def same_owner(protection: TTLProtection) -> bool:
            owner = protection.owner_snapshot
            if terminal_owner.workflow_id is not None:
                if owner.workflow_id != terminal_owner.workflow_id:
                    return False
                if terminal_owner.offload_owner is not None:
                    return owner.offload_owner == terminal_owner.offload_owner
                return True
            if terminal_owner.offload_owner is not None:
                return owner.offload_owner == terminal_owner.offload_owner
            return owner.request_id == terminal_owner.request_id

        detached_keys = [
            key
            for key, protection in self._ttl_protections.items()
            if same_owner(protection)
        ]
        if not detached_keys:
            return

        detached_hashes: set[BlockHashWithGroupId] = set()
        for key in detached_keys:
            protection = self._ttl_protections.pop(key)
            detached_hashes.add(protection.content_handle)
            self.ttl_retention_stats["expired_protections"] += 1
            self._emit_ttl_terminal(
                protection,
                status="cancelled",
                reason="workflow_terminal",
                now=now,
                release_retention=True,
            )
        remaining_hashes = {
            protection.content_handle for protection in self._ttl_protections.values()
        }
        self.ttl_retention_stats["expired_blocks"] += len(
            detached_hashes - remaining_hashes
        )
        self._sync_legacy_ttl_hash_view()

    def _snapshot_ttl_owner(self, request: Request) -> TTLOwnerSnapshot:
        params = getattr(request, "kv_transfer_params", None) or {}
        ownership_epoch = getattr(request, "ownership_epoch", None)
        workflow_id = params.get("offload_workflow_id")
        if not isinstance(workflow_id, str):
            workflow_id = params.get("workflow_id")
        return TTLOwnerSnapshot(
            request_id=self._optional_str(getattr(request, "request_id", None)),
            workflow_id=self._optional_str(workflow_id),
            offload_trace_id=self._optional_str(params.get("offload_trace_id")),
            offload_trace_file=self._optional_str(params.get("offload_trace_file")),
            offload_run_id=self._optional_str(params.get("offload_run_id")),
            offload_phase=self._optional_str(params.get("offload_phase")),
            offload_owner=self._optional_str(getattr(request, "offload_owner", None)),
            ownership_epoch=(
                ownership_epoch
                if isinstance(ownership_epoch, int)
                and not isinstance(ownership_epoch, bool)
                else None
            ),
            stream_prefill_session_id=self._optional_str(
                getattr(request, "stream_prefill_session_id", None)
            ),
            offload_lifecycle_accounting=(
                params.get("offload_lifecycle_accounting") is True
            ),
        )

    @staticmethod
    def _optional_str(value: object) -> str | None:
        return value if isinstance(value, str) else None

    def _expire_ttl_protections(
        self,
        now: float,
        *,
        physical_slot: int | None = None,
        content_handles: set[BlockHashWithGroupId] | None = None,
    ) -> None:
        expired_keys = []
        for key, protection in self._ttl_protections.items():
            if physical_slot is not None and protection.physical_slot != physical_slot:
                continue
            if (
                content_handles is not None
                and protection.content_handle not in content_handles
            ):
                continue
            if protection.deadline is not None and now >= protection.deadline:
                expired_keys.append(key)

        expired_hashes: set[BlockHashWithGroupId] = set()
        for key in expired_keys:
            protection = self._ttl_protections.pop(key)
            expired_hashes.add(protection.content_handle)
            self.ttl_retention_stats["expired_protections"] += 1
            self._emit_ttl_terminal(
                protection,
                status="completed",
                reason="deadline_elapsed",
                now=now,
                release_retention=True,
            )
        remaining_hashes = {
            protection.content_handle for protection in self._ttl_protections.values()
        }
        self.ttl_retention_stats["expired_blocks"] += len(
            expired_hashes - remaining_hashes
        )
        if expired_keys:
            self._sync_legacy_ttl_hash_view()

    def _terminate_ttl_protections(
        self,
        physical_slot: int,
        allocation_generation: int,
        *,
        status: Literal["completed", "failed", "cancelled"],
        reason: str,
        now: float,
        content_handles: set[BlockHashWithGroupId] | None = None,
    ) -> tuple[TTLProtection, ...]:
        matched_keys = [
            key
            for key, protection in self._ttl_protections.items()
            if protection.physical_slot == physical_slot
            and protection.allocation_generation == allocation_generation
            and (
                content_handles is None or protection.content_handle in content_handles
            )
        ]
        protections = tuple(self._ttl_protections.pop(key) for key in matched_keys)
        for protection in protections:
            self._emit_ttl_terminal(
                protection,
                status=status,
                reason=reason,
                now=now,
                release_retention=False,
            )
        for binding in {
            protection.retention_binding
            for protection in protections
            if protection.retention_binding is not None
        }:
            self._release_unused_retention_binding(
                binding,
                reason=reason,
                timestamp=now,
            )
        if matched_keys:
            self._sync_legacy_ttl_hash_view()
        return protections if self.enable_gpu_lifecycle_records else ()

    def _sync_legacy_ttl_hash_view(self) -> None:
        protected_hashes: dict[BlockHashWithGroupId, float | None] = {}
        for protection in self._ttl_protections.values():
            block_hash = protection.content_handle
            deadline = protection.deadline
            if block_hash not in protected_hashes:
                protected_hashes[block_hash] = deadline
                continue
            previous = protected_hashes[block_hash]
            if previous is None or deadline is None:
                protected_hashes[block_hash] = None
            else:
                protected_hashes[block_hash] = max(previous, deadline)
        self.ttl_protected_block_hashes.clear()
        self.ttl_protected_block_hashes.update(protected_hashes)

    def _ttl_protected_until_for_block(
        self,
        request: Request,
        logical_block_id: int,
    ) -> float | None | object:
        policy = self._ttl_policy_for_block(request, logical_block_id)
        if not isinstance(policy, tuple):
            return _NO_TTL_PROTECTION
        duration, _, _ = policy
        if duration is None:
            return None
        return time.monotonic() + duration / 1000.0

    def _ttl_duration_for_block(
        self,
        request: Request,
        logical_block_id: int,
    ) -> float | None | object:
        policy = self._ttl_policy_for_block(request, logical_block_id)
        if not isinstance(policy, tuple):
            return _NO_TTL_PROTECTION
        return policy[0]

    def _ttl_policy_for_block(
        self,
        request: Request,
        logical_block_id: int,
    ) -> tuple[float | None, str | None, str] | object:
        params = getattr(request, "kv_transfer_params", None) or {}
        if params.get("kv_policy_scope") not in {"ttl_only", "full"}:
            return _NO_TTL_PROTECTION
        intents = params.get("kv_policy_intents") or ()
        segments = {
            segment.get("segment_id"): segment
            for segment in params.get("kv_segments") or ()
            if isinstance(segment, dict)
        }
        for intent in intents:
            if not isinstance(intent, dict):
                continue
            if intent.get("action") != "keep_gpu_protected":
                continue
            if logical_block_id not in set(intent.get("logical_block_ids") or ()):
                continue
            raw_segment_id = intent.get("segment_id")
            segment_id = raw_segment_id if isinstance(raw_segment_id, str) else None
            segment = segments.get(raw_segment_id) or {}
            if segment.get("ttl_state") == "ttl_invalid":
                continue
            raw_reason = intent.get("reason", segment.get("policy_reason"))
            policy_reason = (
                raw_reason if isinstance(raw_reason, str) else "keep_gpu_protected"
            )
            duration = segment.get("ttl_duration")
            if (
                isinstance(duration, (int, float))
                and not isinstance(duration, bool)
                and duration > 0
            ):
                return float(duration), segment_id, policy_reason
            if segment.get("task_tier") == "l0":
                return None, segment_id, policy_reason
        return _NO_TTL_PROTECTION

    def _record_cache_mapping_removal(
        self,
        block: KVCacheBlock,
        removed_hashes: list[BlockHashWithGroupId],
        reason: str,
    ) -> None:
        block_id = block.block_id
        generation = self._allocation_generations[block_id]
        content_handles = set(removed_hashes)
        timestamp = time.monotonic()
        self._terminate_ttl_protections(
            block_id,
            generation,
            status="cancelled",
            reason=reason,
            now=timestamp,
            content_handles=content_handles,
        )
        for content_handle in removed_hashes:
            self._close_gpu_content_mapping(
                block_id,
                generation,
                content_handle,
                reason=reason,
                timestamp=timestamp,
            )
        if self._slot_content_handles is not None:
            self._slot_content_handles[block_id].difference_update(content_handles)

    def _record_physical_release(
        self,
        block: KVCacheBlock,
        reason: str,
        removed_hashes: Iterable[BlockHashWithGroupId],
        *,
        timestamp: float | None = None,
    ) -> None:
        block_id = block.block_id
        generation = self._allocation_generations[block_id]
        if generation == 0:
            return
        self._assert_no_hard_kv_lease_refs(block, operation="physically release")
        released_generations = self._released_allocation_generations
        if (
            released_generations is not None
            and released_generations[block_id] == generation
        ):
            return
        if timestamp is None:
            timestamp = (
                time.monotonic()
                if self._ttl_protections or self.enable_gpu_lifecycle_records
                else 0.0
            )
        self._expire_ttl_protections(timestamp, physical_slot=block_id)
        protections = self._terminate_ttl_protections(
            block_id,
            generation,
            status="cancelled",
            reason=reason,
            now=timestamp,
        )
        if not self.enable_gpu_lifecycle_records:
            return

        slot_content_handles = self._slot_content_handles
        producer_bindings = self._allocation_producer_bindings
        allocation_states = self._gpu_allocation_states
        mappings = self._gpu_content_mappings
        assert slot_content_handles is not None
        assert released_generations is not None
        assert producer_bindings is not None
        assert allocation_states is not None
        assert mappings is not None
        allocation_key = (block_id, generation)
        state = allocation_states.get(allocation_key)
        if state is None:
            raise ValueError(
                f"GPU physical release has no allocation state: {allocation_key}"
            )
        content_handles = slot_content_handles[block_id] | set(removed_hashes)
        if state.allocation_event_id is None:
            for mapping_key in [key for key in mappings if key[:2] == allocation_key]:
                mappings.pop(mapping_key)
            allocation_states.pop(allocation_key)
            slot_content_handles[block_id].clear()
            released_generations[block_id] = generation
            return

        producer_binding = producer_bindings.get(allocation_key)
        if producer_binding is None or state.producer_binding != producer_binding:
            raise ValueError("strict GPU physical release lost producer binding")
        live_request_bindings = [
            binding
            for request_bindings in (self._request_allocation_bindings or {}).values()
            for binding in request_bindings.values()
            if binding.physical_slot == block_id
            and binding.allocation_generation == generation
            and binding.binding_id is not None
        ]
        if live_request_bindings:
            raise ValueError("strict GPU physical release has live request bindings")
        if any(
            binding.physical_slot == block_id
            and binding.allocation_generation == generation
            for binding in (self._workflow_retention_bindings or {}).values()
        ):
            raise ValueError("strict GPU physical release has live retention bindings")
        if any(
            protection.physical_slot == block_id
            and protection.allocation_generation == generation
            for protection in self._ttl_protections.values()
        ):
            raise ValueError("strict GPU physical release has live leases")
        mapped_handles = sorted(
            (
                mapping.content_handle
                for mapping_key, mapping in mappings.items()
                if mapping_key[:2] == allocation_key
            ),
            key=bytes,
        )
        for content_handle in mapped_handles:
            self._close_gpu_content_mapping(
                block_id,
                generation,
                content_handle,
                reason=reason,
                timestamp=timestamp,
            )
        prefix = self._gpu_allocation_prefix(
            producer_binding.owner_snapshot,
            block_id,
            generation,
            producer_binding.group_idx,
        )
        self._append_gpu_lifecycle_record(
            event="physical_released",
            action="evict",
            status="completed",
            reason=reason,
            timestamp=timestamp,
            physical_slot=block_id,
            allocation_generation=generation,
            operation_id=f"{prefix}:evict",
            event_id=f"{prefix}:evict:completed",
            parent_event_id=state.allocation_event_id,
            owner_snapshot=producer_binding.owner_snapshot,
            group_idx=producer_binding.group_idx,
            content_handles=tuple(sorted(content_handles, key=bytes)),
            protections=protections,
            physical_release=True,
            bindings=(producer_binding,),
        )
        producer_bindings.pop(allocation_key)
        allocation_states.pop(allocation_key)
        slot_content_handles[block_id].clear()
        released_generations[block_id] = generation

    def _maybe_evict_cached_block(
        self,
        block: KVCacheBlock,
        *,
        reason: str = "capacity",
        physical_release: bool = False,
        timestamp: float | None = None,
    ) -> bool:
        """
        If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.
            reason: Lifecycle reason for removing the cached mapping.
            physical_release: Whether the physical allocation will be reused.

        Returns:
            True if the block is evicted, False otherwise.
        """
        # Clean up metrics tracking first to prevent leaks
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)

        evicted_hashes = self._remove_cached_block_hashes(
            block,
            reason=reason,
            record_lifecycle=not physical_release,
        )
        if physical_release:
            self._record_physical_release(
                block,
                reason,
                evicted_hashes,
                timestamp=timestamp,
            )
        if not evicted_hashes:
            # The block doesn't have hash, eviction is not needed
            return False

        self.prefix_cache_evicted_blocks += 1
        self._emit_block_removed_events(evicted_hashes)
        return True

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.
        """
        self._acquire_block_refs(blocks, record_access=True)

    def _acquire_block_refs(
        self,
        blocks: Sequence[KVCacheBlock],
        *,
        record_access: bool,
    ) -> None:
        """Acquire runtime references with optional cache-access accounting."""

        for block in blocks:
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if record_access and self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """Free a list of blocks. The blocks should be ordered by their
        eviction priority, where the first block will be evicted first.

        Args:
            ordered_blocks: A list of blocks to free ordered by their eviction
                priority.
        """
        # Identify blocks with hash (LRU cache) and without it (will never match in APC)
        blocks_with_hash = []
        blocks_without_hash = []
        for block in ordered_blocks:
            block.ref_cnt -= 1
            if block.ref_cnt == 0 and not block.is_null:
                if block.block_hash is None:
                    blocks_without_hash.append(block)
                else:
                    blocks_with_hash.append(block)

        # Blocks without hash always get evicted first - prepend them last to the tail
        self.free_block_queue.prepend_n(blocks_without_hash)
        self.free_block_queue.append_n(blocks_with_hash)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.
        """
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            self._maybe_evict_cached_block(block, reason="connector_invalidation")

    def close_workflow_lifecycle(self, request: Request) -> None:
        """Close every idle strict allocation produced by a terminal workflow."""

        owner = self._snapshot_ttl_owner(request)
        if not owner.offload_lifecycle_accounting:
            return
        self._validate_strict_gpu_owner(owner)
        self.close_lifecycle_run(
            run_id=owner.offload_run_id,
            phase=owner.offload_phase,
            workflow_id=owner.workflow_id,
            reason="workflow_terminal",
        )

    def close_lifecycle_run(
        self,
        *,
        run_id: str | None = None,
        phase: str | None = None,
        workflow_id: str | None = None,
        reason: str = "run_end",
    ) -> None:
        """Close strict, idle generations and reject any residual live reference."""

        allocation_states = self._gpu_allocation_states
        if allocation_states is None:
            return

        def matches(state: GPUAllocationState) -> bool:
            producer = state.producer_binding
            if producer is None or state.allocation_event_id is None:
                return False
            owner = producer.owner_snapshot
            return (
                (run_id is None or owner.offload_run_id == run_id)
                and (phase is None or owner.offload_phase == phase)
                and (workflow_id is None or owner.workflow_id == workflow_id)
            )

        states = sorted(
            (state for state in allocation_states.values() if matches(state)),
            key=lambda state: (state.physical_slot, state.allocation_generation),
        )
        referenced = [
            (
                state.physical_slot,
                state.allocation_generation,
                self.blocks[state.physical_slot].ref_cnt,
            )
            for state in states
            if self.blocks[state.physical_slot].ref_cnt != 0
        ]
        if referenced:
            raise ValueError(
                "strict GPU lifecycle barrier found live runtime references: "
                f"{referenced}"
            )

        timestamp = time.monotonic()
        for state in states:
            slot = state.physical_slot
            generation = state.allocation_generation
            self._terminate_ttl_protections(
                slot,
                generation,
                status="cancelled",
                reason=reason,
                now=timestamp,
            )
            self._release_allocation_request_bindings(
                slot,
                generation,
                reason=reason,
                timestamp=timestamp,
            )
            block = self.blocks[slot]
            removed_hashes = self._remove_cached_block_hashes(
                block,
                reason=reason,
                record_lifecycle=False,
            )
            self._emit_block_removed_events(removed_hashes)
            self._record_physical_release(
                block,
                reason,
                removed_hashes,
                timestamp=timestamp,
            )

        residual_states = [
            (state.physical_slot, state.allocation_generation)
            for state in allocation_states.values()
            if matches(state)
        ]
        if residual_states:
            raise ValueError(
                f"strict GPU lifecycle barrier left live generations: {residual_states}"
            )

    def _release_allocation_request_bindings(
        self,
        physical_slot: int,
        allocation_generation: int,
        *,
        reason: str,
        timestamp: float,
    ) -> None:
        request_bindings = self._request_allocation_bindings
        if request_bindings is None:
            return
        for request_id, bindings in list(request_bindings.items()):
            matched_keys = [
                key
                for key, binding in bindings.items()
                if binding.physical_slot == physical_slot
                and binding.allocation_generation == allocation_generation
            ]
            for key in matched_keys:
                self._release_gpu_binding(
                    bindings.pop(key),
                    reason=reason,
                    timestamp=timestamp,
                )
            if not bindings:
                request_bindings.pop(request_id)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalid prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.
        """
        num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
        if num_used_blocks != 1:  # The null block is always marked as used
            logger.warning(
                "Failed to reset prefix cache because some "
                "blocks (%d) are not freed yet",
                num_used_blocks - 1,
            )
            return False

        # Record mapping invalidation while physical slots retain their current
        # generation until they are allocated again.
        for block in self.blocks:
            removed_hashes = self._remove_cached_block_hashes(
                block, reason="prefix_cache_reset"
            )
            self._emit_block_removed_events(removed_hashes)

        # Remove all hashes so that no new blocks will hit.
        self.cached_block_hash_to_block = BlockHashToBlockMap()
        self.cached_block_hashes_by_block.clear()
        self.close_lifecycle_run(reason="reset")
        if self._ttl_protections:
            raise ValueError("prefix-cache reset left live TTL leases")
        self.ttl_protected_block_hashes.clear()

        # Remove all hashes from all blocks.
        for block in self.blocks:
            block.reset_hash()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Get the number of free blocks in the pool.

        Returns:
            The number of free blocks.
        """
        return self.free_block_queue.num_free_blocks

    def get_usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).
        """

        # Subtract 1 to account for null block.
        total_gpu_blocks = self.num_gpu_blocks - 1
        if not total_gpu_blocks:
            return 0
        return 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)

    def take_events(self) -> list[KVCacheEvent]:
        """Atomically takes all events and clears the queue.

        Returns:
            A list of KV cache events.
        """
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events
