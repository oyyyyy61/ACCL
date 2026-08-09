# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import create_requests
from vllm.v1.core.block_pool import BlockPool, HardKVLeaseLineage
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import RequestStatus


def _request(num_blocks: int = 4):
    return SimpleNamespace(
        request_id="lease-source",
        ownership_epoch=0,
        offload_owner=None,
        stream_prefill_session_id=None,
        all_token_ids=list(range(num_blocks * 16)),
        block_hashes=[BlockHash(bytes([idx + 1])) for idx in range(num_blocks)],
        lora_request=None,
        mm_features=[],
        cache_salt=None,
        prompt_embeds=None,
        _prompt_embeds_per_block_hashes={},
        kv_transfer_params={"kv_policy_scope": "disabled"},
    )


def _cached_blocks(pool: BlockPool, num_blocks: int):
    blocks = pool.get_new_blocks(num_blocks)
    pool.cache_full_blocks(
        request=_request(num_blocks),
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=num_blocks,
        block_size=16,
        kv_cache_group_id=0,
    )
    return blocks


def _state_digest(pool: BlockPool):
    return (
        tuple(block.block_id for block in pool.free_block_queue.get_all_free_blocks()),
        pool.free_block_queue.num_free_blocks,
        tuple(block.ref_cnt for block in pool.blocks),
        pool.allocation_generations,
        tuple(
            tuple(sorted(map(repr, pool._current_block_hashes(block))))
            for block in pool.blocks
        ),
        pool.get_hard_kv_leases(),
        tuple(
            sorted(
                (key, tuple(sorted(lease_ids)))
                for key, lease_ids in pool._hard_kv_lease_refs.items()
            )
        ),
        pool._hard_kv_lease_epoch,
        pool._hard_kv_lease_issued_through,
        pool.get_hard_kv_lease_tombstones(),
        pool._hard_kv_lease_event_sequence,
        tuple(pool._hard_kv_lease_events),
        pool._hard_kv_lease_terminal_event_reservations,
        tuple(sorted(pool.hard_kv_lease_stats.items())),
        pool.prefix_cache_evicted_blocks,
    )


def test_hard_lease_holds_physical_blocks_and_release_is_exact():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = _cached_blocks(pool, 2)
    access_events: list[int] = []
    pool.metrics_collector = SimpleNamespace(
        on_block_accessed=lambda block: access_events.append(block.block_id)
    )

    lease = pool.acquire_hard_kv_lease(
        "parent-a",
        blocks,
        max_hold_ms=1000.0,
    )
    pool.free_blocks(reversed(blocks))

    assert pool.get_num_free_blocks() == 1
    assert [block.ref_cnt for block in blocks] == [1, 1]
    free_block_ids = {
        block.block_id for block in pool.free_block_queue.get_all_free_blocks()
    }
    assert free_block_ids.isdisjoint(block.block_id for block in blocks)
    assert access_events == []
    generations = {
        block.block_id: pool.allocation_generations[block.block_id] for block in blocks
    }
    content_handles = {
        block.block_id: pool._current_block_hashes(block) for block in blocks
    }

    released = pool.release_hard_kv_lease(
        lease.lease_id,
        reason="test_release",
    )

    assert released.released_references == 2
    assert released.marginal_reclaimable_blocks == 2
    assert released.free_blocks_after - released.free_blocks_before == 2
    assert pool.get_num_free_blocks() == 3
    assert [block.ref_cnt for block in blocks] == [0, 0]
    for block in blocks:
        assert (
            pool.allocation_generations[block.block_id] == generations[block.block_id]
        )
        assert pool._current_block_hashes(block) == content_handles[block.block_id]
        for content_handle in content_handles[block.block_id]:
            assert pool.cached_block_hash_to_block.contain(
                content_handle,
                block.block_id,
            )


def test_hard_lease_release_flips_block_allocation():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = _cached_blocks(pool, 2)
    lease = pool.acquire_hard_kv_lease(
        "parent-flip",
        blocks,
        max_hold_ms=1000.0,
    )
    pool.free_blocks(reversed(blocks))

    with pytest.raises(ValueError, match="Cannot get 2 free blocks"):
        pool.get_new_blocks(2)

    pool.release_hard_kv_lease(lease.lease_id, reason="admission_pressure")
    allocated = pool.get_new_blocks(2)

    assert len(allocated) == 2


def test_overlapping_hard_leases_use_set_marginal_reclaimability():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    assert block.ref_cnt == 1
    lease_a = pool.acquire_hard_kv_lease(
        "parent-overlap-a",
        [block],
        max_hold_ms=1000.0,
    )
    assert block.ref_cnt == 2
    assert (
        len(
            pool._hard_kv_lease_refs[
                (block.block_id, pool.allocation_generations[block.block_id])
            ]
        )
        == 1
    )
    lease_b = pool.acquire_hard_kv_lease(
        "parent-overlap-b",
        [block],
        max_hold_ms=1000.0,
    )
    pool.free_blocks([block])

    state_before_query = _state_digest(pool)
    counterfactual_a = pool.get_hard_kv_lease_counterfactual([lease_a.lease_id])
    assert counterfactual_a.marginal_reclaimable_blocks == 0
    assert pool.get_hard_kv_lease_counterfactual([lease_a.lease_id]) == counterfactual_a
    assert _state_digest(pool) == state_before_query
    assert (
        pool.get_hard_kv_lease_counterfactual(
            [lease_b.lease_id]
        ).marginal_reclaimable_blocks
        == 0
    )
    joint = pool.get_hard_kv_lease_counterfactual([lease_a.lease_id, lease_b.lease_id])
    assert joint.marginal_reclaimable_blocks == 1

    first = pool.release_hard_kv_lease(
        lease_a.lease_id,
        reason="overlap_first",
    )
    second = pool.release_hard_kv_lease(
        lease_b.lease_id,
        reason="overlap_last",
    )

    assert first.free_blocks_after == first.free_blocks_before
    assert second.free_blocks_after - second.free_blocks_before == 1


def test_overlapping_hard_leases_batch_release_matches_counterfactual():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    assert block.ref_cnt == 1
    lease_a = pool.acquire_hard_kv_lease(
        "parent-batch-a",
        [block],
        max_hold_ms=1000.0,
    )
    assert block.ref_cnt == 2
    assert (
        len(
            pool._hard_kv_lease_refs[
                (block.block_id, pool.allocation_generations[block.block_id])
            ]
        )
        == 1
    )
    lease_b = pool.acquire_hard_kv_lease(
        "parent-batch-b",
        [block],
        max_hold_ms=1000.0,
    )
    pool.free_blocks([block])
    lease_ids = [lease_a.lease_id, lease_b.lease_id]
    counterfactual = pool.get_hard_kv_lease_counterfactual(lease_ids)

    released = pool.release_hard_kv_leases(
        lease_ids,
        reason="batch_pressure",
    )

    observed_delta = released.free_blocks_after - released.free_blocks_before
    assert counterfactual.marginal_reclaimable_blocks == 1
    assert released.marginal_reclaimable_blocks == 1
    assert observed_delta == counterfactual.marginal_reclaimable_blocks
    assert released.released_lease_ids == tuple(lease_ids)
    assert pool.get_hard_kv_leases() == ()


def test_active_request_reference_reduces_lease_marginal_capacity():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "parent-live",
        [block],
        max_hold_ms=1000.0,
    )

    counterfactual = pool.get_hard_kv_lease_counterfactual([lease.lease_id])
    released = pool.release_hard_kv_lease(
        lease.lease_id,
        reason="live_request",
    )

    assert counterfactual.marginal_reclaimable_blocks == 0
    assert released.free_blocks_after == released.free_blocks_before
    assert block.ref_cnt == 1
    pool.free_blocks([block])


def test_lease_only_reference_cannot_bootstrap_another_hard_lease():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="lease-only-bootstrap",
    )
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "lease-only-source",
        [block],
        max_hold_ms=1000.0,
        now=1.0,
    )
    pool.free_blocks([block])
    assert block.ref_cnt == 1
    state_before = _state_digest(pool)

    with pytest.raises(ValueError, match="no active request reference"):
        pool.acquire_hard_kv_lease(
            "lease-only-second-owner",
            [block],
            max_hold_ms=1000.0,
            now=1.1,
        )

    assert _state_digest(pool) == state_before
    pool.release_hard_kv_lease(
        lease.lease_id,
        reason="test_cleanup",
        now=1.2,
    )


def test_stale_generation_release_fails_closed_for_entire_lease():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = _cached_blocks(pool, 2)
    lease = pool.acquire_hard_kv_lease(
        "parent-stale",
        blocks,
        max_hold_ms=1000.0,
    )
    pool.free_blocks(reversed(blocks))
    stale_block = blocks[0]
    old_generation = pool._allocation_generations[stale_block.block_id]
    pool._allocation_generations[stale_block.block_id] += 1
    free_before = pool.free_block_queue.num_free_blocks
    refs_before = [block.ref_cnt for block in blocks]

    with pytest.raises(RuntimeError, match="generation mismatch"):
        pool.release_hard_kv_lease(lease.lease_id, reason="stale")

    assert pool.free_block_queue.num_free_blocks == free_before
    assert [block.ref_cnt for block in blocks] == refs_before
    assert pool.get_hard_kv_leases() == (lease,)

    pool._allocation_generations[stale_block.block_id] = old_generation
    pool.release_hard_kv_lease(lease.lease_id, reason="test_cleanup")


def test_corrupt_free_list_membership_release_fails_closed():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "parent-free-list-corrupt",
        [block],
        max_hold_ms=1000.0,
    )
    pool.free_blocks([block])
    block.prev_free_block = pool.free_block_queue.fake_free_list_head
    state_before = _state_digest(pool)

    with pytest.raises(RuntimeError, match="remains in the free queue"):
        pool.release_hard_kv_lease(lease.lease_id, reason="corrupt_free_list")

    assert _state_digest(pool) == state_before
    block.prev_free_block = None
    pool.release_hard_kv_lease(lease.lease_id, reason="test_cleanup")


def test_hard_lease_deadline_releases_capacity_once(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "parent-deadline",
        [block],
        max_hold_ms=50.0,
    )
    pool.free_blocks([block])
    free_while_leased = pool.get_num_free_blocks()
    clock[0] = 100.051

    state_before_capacity_query = _state_digest(pool)
    assert pool.get_num_free_blocks() == free_while_leased
    assert _state_digest(pool) == state_before_capacity_query
    expired = pool.expire_hard_kv_leases(clock[0])

    assert expired is not None
    assert expired.marginal_reclaimable_blocks == 1
    assert pool.get_num_free_blocks() == free_while_leased + 1
    assert pool.get_hard_kv_leases() == ()
    assert pool.hard_kv_lease_stats["expired_leases"] == 1
    repeated = pool.release_hard_kv_lease(
        lease.lease_id,
        reason="repeated_after_expiry",
    )
    assert repeated.released_references == 0
    assert repeated.free_blocks_after == repeated.free_blocks_before


def test_hard_lease_release_is_idempotent():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "parent-idempotent",
        [block],
        max_hold_ms=1000.0,
    )
    pool.free_blocks([block])

    first = pool.release_hard_kv_lease(lease.lease_id, reason="first")
    second = pool.release_hard_kv_lease(lease.lease_id, reason="second")

    assert first.released_lease_ids == (lease.lease_id,)
    assert second.released_lease_ids == ()
    assert second.already_terminal_lease_ids == (lease.lease_id,)
    assert second.released_references == 0
    assert second.free_blocks_after == second.free_blocks_before


def test_terminal_lease_replay_cannot_release_reused_generation():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "parent-replay",
        [block],
        max_hold_ms=1000.0,
    )
    pool.free_blocks([block])
    old_generation = pool.allocation_generations[block.block_id]
    pool.release_hard_kv_lease(lease.lease_id, reason="initial_release")
    (reused,) = pool.get_new_blocks(1)
    assert reused is block
    assert pool.allocation_generations[block.block_id] == old_generation + 1
    state_before_replay = _state_digest(pool)

    replay = pool.release_hard_kv_lease(
        lease.lease_id,
        reason="stale_replay",
    )

    assert replay.released_references == 0
    assert replay.marginal_reclaimable_blocks == 0
    assert _state_digest(pool) == state_before_replay


def test_hard_lease_deduplicates_physical_blocks():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)

    lease = pool.acquire_hard_kv_lease(
        "parent-duplicate",
        [block, block, block],
        max_hold_ms=1000.0,
    )

    assert len(lease.blocks) == 1
    assert block.ref_cnt == 2
    pool.free_blocks([block])
    released = pool.release_hard_kv_lease(lease.lease_id, reason="deduplicated")
    assert released.released_references == 1
    assert released.marginal_reclaimable_blocks == 1


def test_hard_lease_rejects_ineligible_blocks_before_mutation():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    initial_free = pool.get_num_free_blocks()

    with pytest.raises(ValueError, match="null block"):
        pool.acquire_hard_kv_lease(
            "parent-null",
            [pool.null_block],
            max_hold_ms=1000.0,
        )
    assert pool.get_num_free_blocks() == initial_free

    (unhashed,) = pool.get_new_blocks(1)
    unhashed_ref_cnt = unhashed.ref_cnt
    with pytest.raises(ValueError, match="no reusable cached content"):
        pool.acquire_hard_kv_lease(
            "parent-unhashed",
            [unhashed],
            max_hold_ms=1000.0,
        )
    assert unhashed.ref_cnt == unhashed_ref_cnt
    pool.free_blocks([unhashed])

    (cached,) = _cached_blocks(pool, 1)
    foreign = KVCacheBlock(cached.block_id)
    cached_ref_cnt = cached.ref_cnt
    with pytest.raises(ValueError, match="does not belong to this pool"):
        pool.acquire_hard_kv_lease(
            "parent-foreign",
            [foreign],
            max_hold_ms=1000.0,
        )
    assert cached.ref_cnt == cached_ref_cnt
    assert pool.get_hard_kv_leases() == ()
    pool.free_blocks([cached])
    idle_state = _state_digest(pool)

    with pytest.raises(ValueError, match="no active request reference"):
        pool.acquire_hard_kv_lease(
            "parent-idle",
            [cached],
            max_hold_ms=1000.0,
        )

    assert _state_digest(pool) == idle_state
    assert pool.get_hard_kv_leases() == ()


def test_nonfinite_computed_deadline_is_rejected_before_mutation():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    state_before = _state_digest(pool)

    with pytest.raises(ValueError, match="deadline must be finite"):
        pool.acquire_hard_kv_lease(
            "parent-overflow",
            [block],
            max_hold_ms=sys.float_info.max,
            now=sys.float_info.max,
        )

    assert _state_digest(pool) == state_before
    pool.free_blocks([block])


def test_content_invalidation_terminates_hard_lease_before_unmapping():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "parent-invalidated",
        [block],
        max_hold_ms=1000.0,
    )
    pool.free_blocks([block])
    free_before = pool.get_num_free_blocks()

    pool.evict_blocks({block.block_id})

    assert pool.get_hard_kv_leases() == ()
    assert pool.get_num_free_blocks() == free_before + 1
    assert block.ref_cnt == 0
    assert pool._current_block_hashes(block) == ()
    assert pool.free_block_queue.get_all_free_blocks()[0] is block
    state_before_replay = _state_digest(pool)
    replay = pool.release_hard_kv_lease(
        lease.lease_id,
        reason="replay_after_invalidation",
    )
    assert replay.released_references == 0
    assert _state_digest(pool) == state_before_replay


def test_unknown_hard_lease_release_fails_closed():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    free_before = pool.get_num_free_blocks()

    with pytest.raises(KeyError, match="malformed hard KV lease"):
        pool.release_hard_kv_lease("missing", reason="unknown")

    assert pool.get_num_free_blocks() == free_before
    assert pool.get_hard_kv_leases() == ()


def test_hard_lease_handles_and_terminal_replay_state_are_bounded():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_tombstone_limit=2,
        hard_kv_lease_event_limit=16,
        hard_kv_lease_epoch="bounded-test",
    )
    terminal_ids = []
    for index in range(3):
        (block,) = _cached_blocks(pool, 1)
        lease = pool.acquire_hard_kv_lease(
            f"bounded-owner-{index}",
            [block],
            max_hold_ms=1000.0,
            now=float(index),
        )
        terminal_ids.append(lease.lease_id)
        pool.free_blocks([block])
        pool.release_hard_kv_lease(
            lease.lease_id,
            reason="bounded_terminal",
            now=float(index) + 0.5,
        )

    assert terminal_ids == [
        "hard-kv:bounded-test:1",
        "hard-kv:bounded-test:2",
        "hard-kv:bounded-test:3",
    ]
    assert [
        tombstone.lease_id for tombstone in pool.get_hard_kv_lease_tombstones()
    ] == terminal_ids[-2:]
    assert pool.hard_kv_lease_stats["terminal_compactions"] == 1
    assert pool.get_hard_kv_leases() == ()
    assert pool._hard_kv_lease_terminal_event_reservations == 0

    pool.take_hard_kv_lease_events()
    (reused,) = _cached_blocks(pool, 1)
    current = pool.acquire_hard_kv_lease(
        "bounded-current",
        [reused],
        max_hold_ms=1000.0,
        now=4.0,
    )
    state_before_replay = _state_digest(pool)

    replay = pool.release_hard_kv_lease(
        terminal_ids[0],
        reason="compacted_replay",
        now=4.1,
    )

    assert replay.terminal_compacted_lease_ids == (terminal_ids[0],)
    assert replay.released_lease_ids == ()
    assert _state_digest(pool) == state_before_replay
    pool.free_blocks([reused])
    pool.release_hard_kv_lease(current.lease_id, reason="test_cleanup", now=4.2)


def test_hard_lease_active_handle_limit_fails_before_mutation():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_active_limit=1,
        hard_kv_lease_epoch="active-limit",
    )
    blocks = _cached_blocks(pool, 2)
    first = pool.acquire_hard_kv_lease(
        "active-owner-a",
        [blocks[0]],
        max_hold_ms=1000.0,
        now=1.0,
    )
    state_before = _state_digest(pool)

    with pytest.raises(RuntimeError, match="active-handle limit"):
        pool.acquire_hard_kv_lease(
            "active-owner-b",
            [blocks[1]],
            max_hold_ms=1000.0,
            now=1.1,
        )

    assert _state_digest(pool) == state_before
    pool.free_blocks(reversed(blocks))
    pool.release_hard_kv_lease(first.lease_id, reason="test_cleanup", now=1.2)


@pytest.mark.parametrize(
    "lease_id, match",
    [
        ("malformed", "malformed hard KV lease"),
        ("hard-kv:other-pool:1", "another pool"),
        ("hard-kv:identity-test:2", "future hard KV lease"),
        ("hard-kv:identity-test:01", "malformed hard KV lease"),
    ],
)
def test_invalid_hard_lease_handle_release_is_atomic(lease_id, match):
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="identity-test",
    )
    (block,) = _cached_blocks(pool, 1)
    active = pool.acquire_hard_kv_lease(
        "identity-owner",
        [block],
        max_hold_ms=1000.0,
        now=1.0,
    )
    state_before = _state_digest(pool)

    with pytest.raises(KeyError, match=match):
        pool.release_hard_kv_lease(
            lease_id,
            reason="invalid_handle",
            now=1.1,
        )

    assert _state_digest(pool) == state_before
    pool.free_blocks([block])
    pool.release_hard_kv_lease(active.lease_id, reason="test_cleanup", now=1.2)


def test_hard_lease_renewal_is_bounded_and_late_arrival_cannot_revive():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="renew-test",
    )
    (on_time_block,) = _cached_blocks(pool, 1)
    on_time = pool.acquire_hard_kv_lease(
        "renew-on-time",
        [on_time_block],
        max_hold_ms=100.0,
        now=10.0,
    )
    ref_cnt_before = on_time_block.ref_cnt

    renewed = pool.renew_hard_kv_leases_for_owner(
        "renew-on-time",
        max_hold_ms=200.0,
        now=10.05,
    )

    assert len(renewed) == 1
    assert renewed[0].lease_id == on_time.lease_id
    assert renewed[0].deadline == pytest.approx(10.25)
    assert on_time_block.ref_cnt == ref_cnt_before
    state_after_renewal = _state_digest(pool)
    assert (
        pool.renew_hard_kv_leases_for_owner(
            "renew-on-time",
            max_hold_ms=500.0,
            now=10.06,
        )
        == ()
    )
    assert _state_digest(pool) == state_after_renewal
    assert pool.expire_hard_kv_leases(10.101) is None
    pool.free_blocks([on_time_block])
    expired = pool.expire_hard_kv_leases(10.251)
    assert expired is not None
    assert expired.released_lease_ids == (on_time.lease_id,)

    (late_block,) = _cached_blocks(pool, 1)
    late = pool.acquire_hard_kv_lease(
        "renew-late",
        [late_block],
        max_hold_ms=50.0,
        now=20.0,
    )
    pool.free_blocks([late_block])

    late_expiry = pool.expire_hard_kv_leases(20.051)
    assert late_expiry is not None
    late_renewal = pool.renew_hard_kv_leases_for_owner(
        "renew-late",
        max_hold_ms=200.0,
        now=20.051,
    )

    assert late_renewal == ()
    assert pool.get_hard_kv_leases("renew-late") == ()
    assert pool.release_hard_kv_lease(
        late.lease_id,
        reason="late_replay",
        now=20.052,
    ).already_terminal_lease_ids == (late.lease_id,)
    all_events = pool.take_hard_kv_lease_events()
    on_time_events = [
        event for event in all_events if event.owner_request_id == "renew-on-time"
    ]
    assert [event.event_type for event in on_time_events] == [
        "acquired",
        "renewed",
        "terminal",
    ]
    assert on_time_events[0].deadline == pytest.approx(10.1)
    assert on_time_events[1].deadline == pytest.approx(10.25)
    assert on_time_events[2].deadline == pytest.approx(10.25)
    terminal_events = [event for event in all_events if event.event_type == "terminal"]
    assert [event.terminal_status for event in terminal_events] == [
        "completed",
        "completed",
    ]
    assert pool._hard_kv_lease_terminal_event_reservations == 0


def test_batch_release_with_invalid_handle_is_atomic():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="batch-identity",
    )
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "batch-owner",
        [block],
        max_hold_ms=1000.0,
        now=1.0,
    )
    pool.free_blocks([block])
    state_before = _state_digest(pool)

    with pytest.raises(KeyError, match="future hard KV lease"):
        pool.release_hard_kv_leases(
            [lease.lease_id, "hard-kv:batch-identity:2"],
            reason="invalid_batch",
            now=1.1,
        )

    assert _state_digest(pool) == state_before
    pool.release_hard_kv_lease(lease.lease_id, reason="test_cleanup", now=1.2)


@pytest.mark.parametrize("invalid_now", [float("nan"), float("inf")])
def test_nonfinite_hard_lease_expiry_is_atomic(invalid_now):
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="expiry-time",
    )
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "expiry-owner",
        [block],
        max_hold_ms=1000.0,
        now=10.0,
    )
    state_before = _state_digest(pool)

    with pytest.raises(ValueError, match="expiry time must be finite"):
        pool.expire_hard_kv_leases(invalid_now)

    assert _state_digest(pool) == state_before
    pool.free_blocks([block])
    pool.release_hard_kv_lease(lease.lease_id, reason="test_cleanup", now=10.1)


def test_deadline_equality_expires_and_backward_times_fail_closed():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="deadline-boundary",
    )
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "deadline-owner",
        [block],
        max_hold_ms=100.0,
        now=10.0,
    )
    state_before = _state_digest(pool)

    with pytest.raises(ValueError, match="expiry time precedes acquisition"):
        pool.expire_hard_kv_leases(9.9)
    with pytest.raises(ValueError, match="renewal time precedes acquisition"):
        pool.renew_hard_kv_leases_for_owner(
            "deadline-owner",
            max_hold_ms=100.0,
            now=9.9,
        )
    with pytest.raises(ValueError, match="release time precedes acquisition"):
        pool.release_hard_kv_lease(
            lease.lease_id,
            reason="backward_release",
            now=9.9,
        )
    assert _state_digest(pool) == state_before

    pool.free_blocks([block])
    expired = pool.expire_hard_kv_leases(lease.deadline)
    assert expired is not None
    assert expired.released_lease_ids == (lease.lease_id,)


def test_content_invalidation_preflight_failure_preserves_cache_mapping():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="invalidate-preflight",
    )
    (block,) = _cached_blocks(pool, 1)
    lease = pool.acquire_hard_kv_lease(
        "invalidate-owner",
        [block],
        max_hold_ms=1000.0,
        now=1.0,
    )
    pool.free_blocks([block])
    handles = pool._current_block_hashes(block)
    pool._hard_kv_lease_terminal_event_reservations -= 1
    state_before = _state_digest(pool)

    with pytest.raises(RuntimeError, match="reservation ledger is incomplete"):
        pool.evict_blocks({block.block_id})

    assert _state_digest(pool) == state_before
    assert pool._current_block_hashes(block) == handles
    for handle in handles:
        assert pool.cached_block_hash_to_block.contain(handle, block.block_id)

    pool._hard_kv_lease_terminal_event_reservations += 1
    pool.release_hard_kv_lease(lease.lease_id, reason="test_cleanup", now=1.1)


def test_hard_lease_events_are_per_generation_ordered_and_exact():
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="event-test",
    )
    blocks = _cached_blocks(pool, 2)
    lineage = HardKVLeaseLineage(
        workflow_id="workflow-event",
        source_turn_index=2,
        expected_child_turn_index=3,
        run_id="run-event",
        phase="p0b1",
        trace_id="trace-event",
        trace_file="/tmp/p0b1-event.jsonl",
        operation_id="operation-source-finish",
        parent_event_id="request-finished-event",
    )
    lease = pool.acquire_hard_kv_lease(
        "event-owner",
        blocks,
        max_hold_ms=1000.0,
        now=1.0,
        reason="source_completed",
        lineage=lineage,
    )
    pool.free_blocks(reversed(blocks))
    released = pool.release_hard_kv_lease(
        lease.lease_id,
        reason="arrival_admitted",
        now=1.5,
    )

    events = pool.take_hard_kv_lease_events()

    assert [event.event_type for event in events] == [
        "acquired",
        "acquired",
        "terminal",
        "terminal",
    ]
    assert [event.event_id for event in events] == [
        f"hard-kv-event:event-test:{index}" for index in range(1, 5)
    ]
    for block in blocks:
        block_events = [
            event for event in events if event.physical_slot == block.block_id
        ]
        assert [event.event_type for event in block_events] == [
            "acquired",
            "terminal",
        ]
        assert len({event.allocation_generation for event in block_events}) == 1
        terminal = block_events[-1]
        assert terminal.terminal_status == "cancelled"
        assert terminal.reason == "arrival_admitted"
        assert terminal.set_marginal_reclaimable_blocks == 2
        assert terminal.observed_free_delta == 2
        assert terminal.free_blocks_after - terminal.free_blocks_before == 2
        assert terminal.workflow_id == "workflow-event"
        assert terminal.source_turn_index == 2
        assert terminal.expected_child_turn_index == 3
        assert terminal.run_id == "run-event"
        assert terminal.phase == "p0b1"
        assert terminal.trace_id == "trace-event"
        assert terminal.trace_file == "/tmp/p0b1-event.jsonl"
        assert terminal.parent_event_id == "operation-source-finish"
        assert terminal.aggregate_scope == "lease_set"
    terminal_aggregate_ids = {
        event.aggregate_event_id for event in events if event.event_type == "terminal"
    }
    assert len(terminal_aggregate_ids) == 1
    assert released.marginal_reclaimable_blocks == 2
    assert pool.take_hard_kv_lease_events() == ()
    assert pool._hard_kv_lease_terminal_event_reservations == 0


def test_event_capacity_reserves_terminal_cleanup_and_overflow_is_atomic():
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_event_limit=4,
        hard_kv_lease_epoch="event-limit",
    )
    blocks = _cached_blocks(pool, 2)
    lease = pool.acquire_hard_kv_lease(
        "event-limit-owner",
        blocks,
        max_hold_ms=1000.0,
        now=1.0,
    )
    assert len(pool._hard_kv_lease_events) == 2
    assert pool._hard_kv_lease_terminal_event_reservations == 2
    state_before_renewal = _state_digest(pool)

    with pytest.raises(RuntimeError, match="event buffer is full"):
        pool.renew_hard_kv_leases_for_owner(
            "event-limit-owner",
            max_hold_ms=1000.0,
            now=1.1,
        )

    assert _state_digest(pool) == state_before_renewal
    pool.free_blocks(reversed(blocks))
    released = pool.release_hard_kv_lease(
        lease.lease_id,
        reason="terminal_capacity_reserved",
        now=1.2,
    )
    assert released.released_references == 2
    assert len(pool._hard_kv_lease_events) == 4
    assert pool._hard_kv_lease_terminal_event_reservations == 0

    (candidate,) = _cached_blocks(pool, 1)
    state_before_acquire = _state_digest(pool)
    with pytest.raises(RuntimeError, match="event buffer is full"):
        pool.acquire_hard_kv_lease(
            "event-limit-next",
            [candidate],
            max_hold_ms=1000.0,
            now=1.3,
        )
    assert _state_digest(pool) == state_before_acquire

    drained = pool.take_hard_kv_lease_events()
    assert len(drained) == 4
    next_lease = pool.acquire_hard_kv_lease(
        "event-limit-next",
        [candidate],
        max_hold_ms=1000.0,
        now=1.4,
    )
    pool.free_blocks([candidate])
    pool.release_hard_kv_lease(
        next_lease.lease_id,
        reason="test_cleanup",
        now=1.5,
    )
    assert pool._hard_kv_lease_terminal_event_reservations == 0


def _make_admission_manager(
    *,
    num_gpu_blocks: int,
    watermark_blocks: int = 0,
) -> KVCacheManager:
    config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=128,
        max_num_batched_tokens=128,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
        use_eagle=False,
        log_stats=True,
        watermark=0.0,
    )
    manager.watermark_blocks = watermark_blocks
    return manager


def _cache_admission_blocks(
    manager: KVCacheManager,
    request,
    num_blocks: int,
) -> list[KVCacheBlock]:
    blocks = manager.block_pool.get_new_blocks(num_blocks)
    manager.block_pool.cache_full_blocks(
        request=request,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=num_blocks,
        block_size=16,
        kv_cache_group_id=0,
    )
    return blocks


def _admission_fixture(
    *,
    num_gpu_blocks: int,
    candidate_tokens: int,
    target_blocks: int = 0,
    target_leases: int = 0,
    other_blocks: int = 0,
    free_source_refs: bool = True,
    watermark_blocks: int = 0,
):
    manager = _make_admission_manager(
        num_gpu_blocks=num_gpu_blocks,
        watermark_blocks=watermark_blocks,
    )
    target_source, candidate = create_requests(
        2,
        num_tokens=candidate_tokens,
        max_tokens=1,
        same_prompt=True,
        block_size=16,
        req_ids=["target-source", "admission-candidate"],
    )
    target = _cache_admission_blocks(manager, target_source, target_blocks)
    other: list[KVCacheBlock] = []
    if other_blocks:
        _, other_source = create_requests(
            2,
            num_tokens=max(16, other_blocks * 16),
            max_tokens=1,
            same_prompt=False,
            block_size=16,
            req_ids=["unused-source", "other-source"],
        )
        other = _cache_admission_blocks(manager, other_source, other_blocks)

    target_lease_ids = []
    for index in range(target_leases):
        lease = manager.block_pool.acquire_hard_kv_lease(
            f"target-owner-{index}",
            target,
            max_hold_ms=100000.0,
            now=1.0,
        )
        target_lease_ids.append(lease.lease_id)
    other_lease_ids = []
    for index, block in enumerate(other):
        lease = manager.block_pool.acquire_hard_kv_lease(
            f"other-owner-{index}",
            [block],
            max_hold_ms=100000.0,
            now=1.0,
        )
        other_lease_ids.append(lease.lease_id)

    source_blocks = [*target, *other]
    if free_source_refs and source_blocks:
        manager.block_pool.free_blocks(reversed(source_blocks))
    frozen_hits = manager.create_kv_cache_blocks((target,))
    return SimpleNamespace(
        manager=manager,
        pool=manager.block_pool,
        candidate=candidate,
        frozen_hits=frozen_hits,
        target_blocks=target,
        other_blocks=other,
        source_blocks=source_blocks,
        target_lease_ids=tuple(target_lease_ids),
        other_lease_ids=tuple(other_lease_ids),
        lease_ids=tuple([*target_lease_ids, *other_lease_ids]),
    )


def _admission_state_digest(manager: KVCacheManager):
    pool = manager.block_pool
    cache_entries = []
    for block_hash, blocks in pool.cached_block_hash_to_block._cache.items():
        block_ids = (
            (blocks.block_id,)
            if isinstance(blocks, KVCacheBlock)
            else tuple(sorted(blocks))
        )
        cache_entries.append((bytes(block_hash), block_ids))
    block_state = tuple(
        (
            block.block_id,
            block.ref_cnt,
            block.block_hash,
            block.block_hash_num_tokens,
            block.prev_free_block.block_id if block.prev_free_block else None,
            block.next_free_block.block_id if block.next_free_block else None,
            block.is_null,
        )
        for block in pool.blocks
    )
    single_type_state = tuple(
        (
            tuple(
                sorted(
                    (request_id, tuple(block.block_id for block in blocks))
                    for request_id, blocks in single.req_to_blocks.items()
                )
            ),
            tuple(sorted(single.num_cached_block.items())),
            tuple(single.new_block_ids),
        )
        for single in manager.coordinator.single_type_managers
    )
    return (
        _state_digest(pool),
        block_state,
        tuple(sorted(cache_entries)),
        tuple(
            sorted(
                (block_id, tuple(sorted(map(bytes, hashes))))
                for block_id, hashes in pool.cached_block_hashes_by_block.items()
            )
        ),
        tuple(
            sorted(
                (repr(key), repr(value)) for key, value in pool._ttl_protections.items()
            )
        ),
        tuple(
            sorted(
                (bytes(key), value)
                for key, value in pool.ttl_protected_block_hashes.items()
            )
        ),
        tuple(sorted(pool.ttl_retention_stats.items())),
        tuple(pool.kv_event_queue),
        tuple(pool.gpu_lifecycle_records),
        single_type_state,
        repr(manager.prefix_cache_stats),
    )


def _query_admission(
    fixture,
    lease_ids,
    *,
    num_new_tokens: int,
    full_sequence_must_fit: bool = False,
    reserved_blocks: int = 0,
    has_scheduled_reqs: bool = False,
    decision_time: float = 2.0,
):
    return fixture.manager.get_hard_kv_admission_counterfactual(
        fixture.candidate,
        lease_ids,
        frozen_new_computed_blocks=fixture.frozen_hits,
        num_new_local_computed_tokens=len(fixture.target_blocks) * 16,
        num_new_tokens=num_new_tokens,
        num_lookahead_tokens=0,
        full_sequence_must_fit=full_sequence_must_fit,
        reserved_blocks=reserved_blocks,
        has_scheduled_reqs=has_scheduled_reqs,
        decision_time=decision_time,
    )


def _allocate_admission(
    fixture,
    *,
    num_new_tokens: int,
    full_sequence_must_fit: bool = False,
    reserved_blocks: int = 0,
    has_scheduled_reqs: bool = False,
):
    return fixture.manager.allocate_slots(
        fixture.candidate,
        num_new_tokens,
        num_new_computed_tokens=len(fixture.target_blocks) * 16,
        new_computed_blocks=fixture.frozen_hits,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        num_encoder_tokens=0,
        full_sequence_must_fit=full_sequence_must_fit,
        reserved_blocks=reserved_blocks,
        has_scheduled_reqs=has_scheduled_reqs,
    )


def test_hard_admission_counterfactual_identity_and_query_purity():
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=32,
        target_blocks=1,
        other_blocks=1,
    )
    fixture.pool.touch(fixture.other_blocks)
    state_before = _admission_state_digest(fixture.manager)

    first = _query_admission(
        fixture,
        fixture.other_lease_ids,
        num_new_tokens=16,
    )
    second = _query_admission(
        fixture,
        fixture.other_lease_ids,
        num_new_tokens=16,
    )

    assert first == second
    assert _admission_state_digest(fixture.manager) == state_before
    assert first.marginal_reclaimable_blocks == 0
    assert first.candidate_overlap_blocks == 0
    assert first.effective_capacity_gain == 0
    assert first.evictable_prefix_hit_blocks_now == 1
    assert first.feasible_now is first.feasible_after is True
    assert first.kv_admission_flip is False


def test_hard_admission_rejects_truncated_frozen_longest_prefix_purely():
    fixture = _admission_fixture(
        num_gpu_blocks=6,
        candidate_tokens=64,
        target_blocks=2,
        other_blocks=1,
    )
    truncated_hits = fixture.manager.create_kv_cache_blocks(
        ([fixture.target_blocks[0]],)
    )
    state_before = _admission_state_digest(fixture.manager)

    with pytest.raises(RuntimeError, match="complete longest prefix"):
        fixture.manager.get_hard_kv_admission_counterfactual(
            fixture.candidate,
            fixture.other_lease_ids,
            frozen_new_computed_blocks=truncated_hits,
            num_new_local_computed_tokens=16,
            num_new_tokens=48,
            num_lookahead_tokens=0,
            full_sequence_must_fit=False,
            reserved_blocks=0,
            has_scheduled_reqs=False,
            decision_time=2.0,
        )

    assert _admission_state_digest(fixture.manager) == state_before


def test_hard_admission_rejects_nonselected_duplicate_cache_copy_purely():
    fixture = _admission_fixture(
        num_gpu_blocks=6,
        candidate_tokens=32,
        target_blocks=1,
        other_blocks=1,
    )
    (duplicate,) = fixture.pool.get_new_blocks(1)
    fixture.pool.cache_full_blocks(
        request=fixture.candidate,
        blocks=[duplicate],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    assert fixture.pool.cached_block_hash_to_block.contain(
        duplicate.block_hash, duplicate.block_id
    )
    duplicate_hits = fixture.manager.create_kv_cache_blocks(([duplicate],))
    state_before = _admission_state_digest(fixture.manager)

    with pytest.raises(RuntimeError, match="current cache-map selection"):
        fixture.manager.get_hard_kv_admission_counterfactual(
            fixture.candidate,
            fixture.other_lease_ids,
            frozen_new_computed_blocks=duplicate_hits,
            num_new_local_computed_tokens=16,
            num_new_tokens=16,
            num_lookahead_tokens=0,
            full_sequence_must_fit=False,
            reserved_blocks=0,
            has_scheduled_reqs=False,
            decision_time=2.0,
        )

    assert _admission_state_digest(fixture.manager) == state_before


def test_hard_admission_non_target_release_flips_real_step_allocation():
    query_fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=64,
        other_blocks=1,
    )
    state_before = _admission_state_digest(query_fixture.manager)
    result = _query_admission(
        query_fixture,
        query_fixture.lease_ids,
        num_new_tokens=64,
    )
    assert _admission_state_digest(query_fixture.manager) == state_before

    assert result.marginal_reclaimable_blocks == 1
    assert result.candidate_overlap_blocks == 0
    assert result.effective_capacity_gain == 1
    assert result.step_required_blocks_now == 4
    assert result.step_available_blocks_now == 3
    assert result.step_required_blocks_after == 4
    assert result.step_available_blocks_after == 4
    assert result.kv_admission_flip is True
    failed_allocation_state = _admission_state_digest(query_fixture.manager)
    assert _allocate_admission(query_fixture, num_new_tokens=64) is None
    assert _admission_state_digest(query_fixture.manager) == failed_allocation_state
    query_fixture.pool.release_hard_kv_leases(
        query_fixture.lease_ids,
        reason="p0b2_differential",
        now=2.0,
    )
    assert _allocate_admission(query_fixture, num_new_tokens=64) is not None


def test_hard_admission_target_overlap_cancels_release_gain():
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=80,
        target_blocks=1,
        target_leases=1,
    )
    result = _query_admission(
        fixture,
        fixture.lease_ids,
        num_new_tokens=64,
    )

    assert result.marginal_reclaimable_blocks == 1
    assert result.candidate_overlap_blocks == 1
    assert result.effective_capacity_gain == 0
    assert result.step_required_blocks_now == 4
    assert result.step_available_blocks_now == 3
    assert result.step_required_blocks_after == 5
    assert result.step_available_blocks_after == 4
    assert result.feasible_now is result.feasible_after is False
    assert result.kv_admission_flip is False
    failed_allocation_state = _admission_state_digest(fixture.manager)
    assert _allocate_admission(fixture, num_new_tokens=64) is None
    assert _admission_state_digest(fixture.manager) == failed_allocation_state
    fixture.pool.release_hard_kv_leases(
        fixture.lease_ids,
        reason="p0b2_target_differential",
        now=2.0,
    )
    assert _allocate_admission(fixture, num_new_tokens=64) is None


def test_hard_admission_mixed_and_shared_joint_set_marginal():
    fixture = _admission_fixture(
        num_gpu_blocks=6,
        candidate_tokens=80,
        target_blocks=1,
        target_leases=2,
        other_blocks=1,
    )
    target_one = _query_admission(
        fixture,
        fixture.target_lease_ids[:1],
        num_new_tokens=64,
    )
    target_joint = _query_admission(
        fixture,
        fixture.target_lease_ids,
        num_new_tokens=64,
    )
    all_selected = _query_admission(
        fixture,
        fixture.lease_ids,
        num_new_tokens=64,
    )

    assert target_one.marginal_reclaimable_blocks == 0
    assert target_joint.marginal_reclaimable_blocks == 1
    assert target_joint.candidate_overlap_blocks == 1
    assert target_joint.effective_capacity_gain == 0
    assert all_selected.marginal_reclaimable_blocks == 2
    assert all_selected.candidate_overlap_blocks == 1
    assert all_selected.effective_capacity_gain == 1
    assert all_selected.kv_admission_flip is True
    failed_allocation_state = _admission_state_digest(fixture.manager)
    assert _allocate_admission(fixture, num_new_tokens=64) is None
    assert _admission_state_digest(fixture.manager) == failed_allocation_state
    fixture.pool.release_hard_kv_leases(
        fixture.lease_ids,
        reason="p0b2_joint_differential",
        now=2.0,
    )
    assert _allocate_admission(fixture, num_new_tokens=64) is not None


def test_hard_admission_full_gate_flips_while_step_already_fits():
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=64,
        other_blocks=1,
    )
    result = _query_admission(
        fixture,
        fixture.lease_ids,
        num_new_tokens=16,
        full_sequence_must_fit=True,
    )

    assert result.full_required_blocks_now == 4
    assert result.full_available_blocks_now == 3
    assert result.full_required_blocks_after == 4
    assert result.full_available_blocks_after == 4
    assert result.full_feasible_now is False
    assert result.step_feasible_now is True
    assert result.kv_admission_flip is True
    assert result.blocking_gates_now == ("full",)
    failed_allocation_state = _admission_state_digest(fixture.manager)
    assert (
        _allocate_admission(
            fixture,
            num_new_tokens=16,
            full_sequence_must_fit=True,
        )
        is None
    )
    assert _admission_state_digest(fixture.manager) == failed_allocation_state
    fixture.pool.release_hard_kv_leases(
        fixture.lease_ids,
        reason="p0b2_full_differential",
        now=2.0,
    )
    assert (
        _allocate_admission(
            fixture,
            num_new_tokens=16,
            full_sequence_must_fit=True,
        )
        is not None
    )


def test_hard_admission_step_gate_respects_watermark_reserved_and_equality():
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=16,
        other_blocks=1,
        watermark_blocks=1,
    )
    result = _query_admission(
        fixture,
        fixture.lease_ids,
        num_new_tokens=16,
        reserved_blocks=2,
        has_scheduled_reqs=True,
    )

    assert result.watermark_blocks == 1
    assert result.step_required_blocks_now == 2
    assert result.step_available_blocks_now == 1
    assert result.step_required_blocks_after == 2
    assert result.step_available_blocks_after == 2
    assert result.step_feasible_now is False
    assert result.step_feasible_after is True
    assert result.kv_admission_flip is True
    failed_allocation_state = _admission_state_digest(fixture.manager)
    assert (
        _allocate_admission(
            fixture,
            num_new_tokens=16,
            reserved_blocks=2,
            has_scheduled_reqs=True,
        )
        is None
    )
    assert _admission_state_digest(fixture.manager) == failed_allocation_state
    fixture.pool.release_hard_kv_leases(
        fixture.lease_ids,
        reason="p0b2_step_differential",
        now=2.0,
    )
    assert (
        _allocate_admission(
            fixture,
            num_new_tokens=16,
            reserved_blocks=2,
            has_scheduled_reqs=True,
        )
        is not None
    )


def test_hard_admission_dual_gate_remains_blocked_after_step_flip():
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=80,
        other_blocks=1,
    )
    result = _query_admission(
        fixture,
        fixture.lease_ids,
        num_new_tokens=64,
        full_sequence_must_fit=True,
    )

    assert result.step_feasible_now is False
    assert result.step_feasible_after is True
    assert result.full_feasible_now is False
    assert result.full_feasible_after is False
    assert result.feasible_after is False
    assert result.kv_admission_flip is False
    assert result.blocking_gates_after == ("full",)
    failed_allocation_state = _admission_state_digest(fixture.manager)
    assert (
        _allocate_admission(
            fixture,
            num_new_tokens=64,
            full_sequence_must_fit=True,
        )
        is None
    )
    assert _admission_state_digest(fixture.manager) == failed_allocation_state
    fixture.pool.release_hard_kv_leases(
        fixture.lease_ids,
        reason="p0b2_dual_differential",
        now=2.0,
    )
    assert (
        _allocate_admission(
            fixture,
            num_new_tokens=64,
            full_sequence_must_fit=True,
        )
        is None
    )


@pytest.mark.parametrize(
    "mutation, expected_error",
    [
        (
            lambda fixture, kwargs: setattr(
                fixture.candidate, "status", RequestStatus.RUNNING
            ),
            "waiting request",
        ),
        (
            lambda fixture, kwargs: setattr(
                fixture.candidate, "num_computed_tokens", 16
            ),
            "first admission",
        ),
        (lambda fixture, kwargs: kwargs.update(num_lookahead_tokens=1), "lookahead"),
        (lambda fixture, kwargs: kwargs.update(decision_time=True), "finite"),
        (lambda fixture, kwargs: kwargs.update(decision_time=101.0), "active on-time"),
        (
            lambda fixture, kwargs: fixture.pool.cached_block_hash_to_block.pop(
                fixture.target_blocks[0].block_hash,
                fixture.target_blocks[0].block_id,
            ),
            "current cache-map selection",
        ),
        (
            lambda fixture, kwargs: setattr(
                kwargs["frozen_new_computed_blocks"],
                "blocks",
                ([fixture.target_blocks[0], fixture.target_blocks[0]],),
            ),
            "match local computed tokens",
        ),
    ],
)
def test_hard_admission_scope_rejections_are_pure(mutation, expected_error):
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=80,
        target_blocks=1,
        target_leases=1,
    )
    kwargs = {
        "frozen_new_computed_blocks": fixture.frozen_hits,
        "num_new_local_computed_tokens": 16,
        "num_new_tokens": 64,
        "num_lookahead_tokens": 0,
        "full_sequence_must_fit": False,
        "reserved_blocks": 0,
        "has_scheduled_reqs": False,
        "decision_time": 2.0,
    }
    mutation(fixture, kwargs)
    state_before = _admission_state_digest(fixture.manager)

    with pytest.raises((ValueError, RuntimeError), match=expected_error):
        fixture.manager.get_hard_kv_admission_counterfactual(
            fixture.candidate,
            fixture.lease_ids,
            **kwargs,
        )

    assert _admission_state_digest(fixture.manager) == state_before


def test_hard_admission_rejects_derived_coordinator_type_purely():
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=80,
        target_blocks=1,
        target_leases=1,
    )
    coordinator = fixture.manager.coordinator

    class DerivedCoordinator(type(coordinator)):
        pass

    derived = object.__new__(DerivedCoordinator)
    derived.__dict__.update(coordinator.__dict__)
    fixture.manager.coordinator = derived
    state_before = _state_digest(fixture.pool)

    with pytest.raises(RuntimeError, match="unitary coordinator"):
        _query_admission(fixture, fixture.lease_ids, num_new_tokens=64)

    assert _state_digest(fixture.pool) == state_before


def test_hard_admission_rejects_soft_protected_release_generation_purely():
    fixture = _admission_fixture(
        num_gpu_blocks=5,
        candidate_tokens=80,
        target_blocks=1,
        target_leases=1,
    )
    target = fixture.target_blocks[0]
    assert target.block_hash is not None
    fixture.pool._upsert_ttl_protection(
        request=fixture.candidate,
        block=target,
        logical_block_id=0,
        block_hash_with_group_id=target.block_hash,
        duration=100000.0,
        segment_id=None,
        policy_reason="p0b2_scope_test",
        now=1.0,
        refresh=False,
    )
    state_before = _admission_state_digest(fixture.manager)

    with pytest.raises(RuntimeError, match="soft-protected release generations"):
        _query_admission(fixture, fixture.lease_ids, num_new_tokens=64)

    assert _admission_state_digest(fixture.manager) == state_before
