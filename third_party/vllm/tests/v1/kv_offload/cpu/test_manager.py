# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pytest

from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    CPUOffloadingMetrics,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy


def make_req_context(
    req_id: str = "", kv_transfer_params: dict | None = None
) -> ReqContext:
    """Create a ReqContext as production code would, from a request's params."""
    return ReqContext(req_id=req_id, kv_transfer_params=kv_transfer_params)


def make_strict_context(
    trace_file,
    *,
    req_id: str,
    workflow_id: str = "workflow-1",
) -> ReqContext:
    return make_req_context(
        req_id,
        {
            "offload_lifecycle_accounting": True,
            "offload_trace_file": str(trace_file),
            "offload_trace_id": "trace:candidate:cpu-manager",
            "offload_run_id": "run-cpu-manager",
            "offload_phase": "evaluation",
            "offload_workflow_id": workflow_id,
        },
    )


def read_lifecycle_rows(trace_file) -> list[dict]:
    return [
        json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]


_EMPTY_REQ_CTX = make_req_context()


def make_cpu_manager(
    num_blocks: int = 4,
    cache_policy: str = "lru",
    enable_events: bool = False,
    store_threshold: int = 0,
    max_tracker_size: int = 64_000,
    payload_bytes_by_group: tuple[int, ...] | None = None,
    allocated_bytes_per_slot: int | None = None,
) -> CPUOffloadingManager:
    return CPUOffloadingManager(
        num_blocks=num_blocks,
        cache_policy=cache_policy,
        enable_events=enable_events,
        store_threshold=store_threshold,
        max_tracker_size=max_tracker_size,
        payload_bytes_by_group=payload_bytes_by_group,
        allocated_bytes_per_slot=allocated_bytes_per_slot,
    )


@dataclass
class ExpectedPrepareStoreOutput:
    keys_to_store: list[int]
    store_block_ids: list[int]
    evicted_keys: list[int]


def to_key(int_hash: int) -> OffloadKey:
    return make_offload_key(str(int_hash).encode(), 0)


def to_group_key(int_hash: int, group_idx: int) -> OffloadKey:
    return make_offload_key(str(int_hash).encode(), group_idx)


def to_keys(int_hashes: list[int]) -> list[OffloadKey]:
    return [to_key(i) for i in int_hashes]


def verify_store_output(
    prepare_store_output: PrepareStoreOutput | None,
    expected_prepare_store_output: ExpectedPrepareStoreOutput,
):
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == to_keys(
        expected_prepare_store_output.keys_to_store
    )
    assert prepare_store_output.evicted_keys == to_keys(
        expected_prepare_store_output.evicted_keys
    )
    store_spec = prepare_store_output.store_spec
    assert isinstance(store_spec, CPULoadStoreSpec)
    expected_array = np.array(
        expected_prepare_store_output.store_block_ids, dtype=np.int64
    )
    assert np.array_equal(expected_array, store_spec.block_ids)


def verify_load_output(
    prepare_load_output: LoadStoreSpec, expected_prepare_load_output: list[int]
):
    assert isinstance(prepare_load_output, CPULoadStoreSpec)
    expected_array = np.array(expected_prepare_load_output, dtype=np.int64)
    assert np.array_equal(expected_array, prepare_load_output.block_ids)


def verify_events(
    events: Iterable[OffloadingEvent],
    expected_stores: tuple[set[int], ...] = (),
    expected_evictions: tuple[set[int], ...] = (),
):
    stores: list[set[OffloadKey]] = []
    evictions: list[set[OffloadKey]] = []
    for event in events:
        assert event.medium == CPULoadStoreSpec.medium()
        if event.removed:
            evictions.append(set(event.keys))
        else:
            stores.append(set(event.keys))

    def to_key_sets(
        int_sets: tuple[set[int], ...],
    ) -> tuple[set[OffloadKey], ...]:
        return tuple([set(to_keys(list(int_set))) for int_set in int_sets])

    assert tuple(evictions) == to_key_sets(expected_evictions)
    assert tuple(stores) == to_key_sets(expected_stores)


@pytest.mark.parametrize("eviction_policy", ["lru", "arc"])
def test_already_stored_block_not_evicted_during_prepare_store(eviction_policy):
    """
    Regression test: a block that is already stored must not be evicted
    by prepare_store() when it needs to make room for new blocks.
    Applies to both lru and arc policies.

    Scenario:
        - Store blocks [1, 2] and complete.
        - touch([1]) makes block 2 the LRU candidate.
        - prepare_store([2, 3, 4, 5]):
            * block 2 is filtered out as "already stored"
            * but without the fix, block 2 would be evicted as the LRU
              candidate to make room for [3, 4, 5]
        - After complete_store([2, 3, 4, 5]), block 2 must still be present.
    """
    manager = make_cpu_manager(
        num_blocks=4,
        cache_policy=eviction_policy,
        enable_events=True,
    )

    # store [1, 2] and complete
    manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
    manager.complete_store(to_keys([1, 2]), _EMPTY_REQ_CTX)

    # touch [1] to make block 2 the LRU candidate
    manager.touch(to_keys([1]), _EMPTY_REQ_CTX)

    # prepare_store([2, 3, 4, 5]):
    #   - block 2 is already stored -> filtered out of keys_to_store
    #   - block 2 must NOT be evicted even though it is the LRU candidate
    #   - block 1 (ID 0) is evicted instead; new blocks [3,4,5] get IDs 2,3,0
    prepare_store_output = manager.prepare_store(to_keys([2, 3, 4, 5]), _EMPTY_REQ_CTX)
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[3, 4, 5],
            store_block_ids=[2, 3, 0],
            evicted_keys=[1],  # block 1 evicted, not block 2
        ),
    )

    # complete_store must not silently drop block 2
    manager.complete_store(to_keys([2, 3, 4, 5]), _EMPTY_REQ_CTX)

    # block 2 must still be present in the cache
    assert manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.HIT


def test_filter_reused_manager_reports_stores_skipped_counter():
    manager = make_cpu_manager(
        num_blocks=4,
        cache_policy="lru",
        store_threshold=2,
    )

    prepare_store_output = manager.prepare_store(to_keys([1, 2, 3]), _EMPTY_REQ_CTX)

    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[],
            store_block_ids=[],
            evicted_keys=[],
        ),
    )
    stats = manager.get_stats()
    assert stats is not None
    assert stats.reduce()[CPUOffloadingMetrics.STORES_SKIPPED] == 3
    stats = manager.get_stats()
    assert stats is not None
    assert stats.reduce()[CPUOffloadingMetrics.STORES_SKIPPED] == 0


def test_cpu_manager_reports_cache_usage_gauge():
    def check_usage_stats(
        manager: CPUOffloadingManager,
        usage: float,
        occupancy: float,
    ):
        stats = manager.get_stats()
        assert stats is not None
        reduced = stats.reduce()
        assert reduced[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC] == pytest.approx(
            usage
        )
        assert reduced[CPUOffloadingMetrics.CPU_CACHE_OCCUPANCY_PERC] == pytest.approx(
            occupancy
        )

    # Zero-capacity manager always reports 0.0
    manager = make_cpu_manager(num_blocks=0)
    check_usage_stats(manager, 0.0, 0.0)

    # Empty manager (4 blocks, none allocated): usage = 0.0
    manager = make_cpu_manager(num_blocks=4)
    check_usage_stats(manager, 0.0, 0.0)

    # After allocating 2 of 4 blocks: usage = 0.5
    manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
    check_usage_stats(manager, 0.5, 0.5)

    # After filling all 4 blocks: usage = 1.0
    manager.prepare_store(to_keys([3, 4]), _EMPTY_REQ_CTX)
    check_usage_stats(manager, 1.0, 1.0)

    # After completing store, the blocks becomes evictable as it is not actively used
    # and usage drops.
    manager.complete_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
    check_usage_stats(manager, 0.5, 1.0)

    # After completing store, the blocks becomes evictable as it is not actively used
    # and usage drops while occupancy remains full.
    manager.complete_store(to_keys([3, 4]), _EMPTY_REQ_CTX)
    check_usage_stats(manager, 0.0, 1.0)


def test_cpu_manager():
    """
    Tests CPUOffloadingManager with lru policy.
    """
    # initialize a CPU manager with a capacity of 4 blocks
    cpu_manager = make_cpu_manager(num_blocks=4, cache_policy="lru", enable_events=True)

    # prepare store [1, 2]
    prepare_store_output = cpu_manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[1, 2],
            store_block_ids=[0, 1],
            evicted_keys=[],
        ),
    )

    # lookup [1, 2] -> write in-flight, not yet ready
    assert cpu_manager.lookup(to_key(1), _EMPTY_REQ_CTX) is LookupResult.HIT_PENDING
    assert cpu_manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.HIT_PENDING

    # no events so far
    assert list(cpu_manager.take_events()) == []

    # complete store [1, 2]
    cpu_manager.complete_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
    verify_events(cpu_manager.take_events(), expected_stores=({1, 2},))

    # lookup [1, 2]
    assert cpu_manager.lookup(to_key(1), _EMPTY_REQ_CTX) is LookupResult.HIT
    assert cpu_manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.HIT
    assert cpu_manager.lookup(to_key(3), _EMPTY_REQ_CTX) is LookupResult.MISS

    # prepare store [2, 3, 4, 5] -> evicts [1]
    prepare_store_output = cpu_manager.prepare_store(
        to_keys([2, 3, 4, 5]), _EMPTY_REQ_CTX
    )
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[3, 4, 5],
            store_block_ids=[2, 3, 0],
            evicted_keys=[1],
        ),
    )

    # verify eviction event
    verify_events(cpu_manager.take_events(), expected_evictions=({1},))

    # prepare store with no space
    assert cpu_manager.prepare_store(to_keys([1, 6]), _EMPTY_REQ_CTX) is None

    # complete store [2, 3, 4, 5]
    cpu_manager.complete_store(to_keys([2, 3, 4, 5]), _EMPTY_REQ_CTX)

    # lookup (now that we have [2, 3, 4, 5])
    assert cpu_manager.lookup(to_key(1), _EMPTY_REQ_CTX) is LookupResult.MISS
    assert cpu_manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.HIT
    assert cpu_manager.lookup(to_key(3), _EMPTY_REQ_CTX) is LookupResult.HIT
    assert cpu_manager.lookup(to_key(4), _EMPTY_REQ_CTX) is LookupResult.HIT
    assert cpu_manager.lookup(to_key(5), _EMPTY_REQ_CTX) is LookupResult.HIT
    assert cpu_manager.lookup(to_key(0), _EMPTY_REQ_CTX) is LookupResult.MISS

    # prepare load [2, 3]
    prepare_load_output = cpu_manager.prepare_load(to_keys([2, 3]), _EMPTY_REQ_CTX)
    verify_load_output(prepare_load_output, [1, 2])

    # prepare store with no space ([2, 3] is being loaded)
    assert cpu_manager.prepare_store(to_keys([6, 7, 8]), _EMPTY_REQ_CTX) is None

    # complete load [2, 3]. Load changes the eviction list, making 2, 3 recent.
    cpu_manager.complete_load(to_keys([2, 3]), _EMPTY_REQ_CTX)

    # prepare store [6, 7, 8] -> evicts [4, 5, 2] (oldest)
    prepare_store_output = cpu_manager.prepare_store(to_keys([6, 7, 8]), _EMPTY_REQ_CTX)
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[6, 7, 8],
            store_block_ids=[1, 0, 3],
            evicted_keys=[4, 5, 2],
        ),
    )

    # complete store [6, 7, 8]
    cpu_manager.complete_store(to_keys([6, 7, 8]), _EMPTY_REQ_CTX)

    # touch [3, 6, 7] (move to end of LRU order)
    cpu_manager.touch(to_keys([3, 6, 7]), _EMPTY_REQ_CTX)

    # prepare store [7, 9] -> evicts [8] (oldest following previous touch)
    prepare_store_output = cpu_manager.prepare_store(to_keys([9]), _EMPTY_REQ_CTX)
    verify_store_output(
        prepare_store_output,
        ExpectedPrepareStoreOutput(
            keys_to_store=[9],
            store_block_ids=[3],
            evicted_keys=[8],
        ),
    )

    # complete store [7, 9] with failure
    cpu_manager.complete_store(to_keys([7, 9]), _EMPTY_REQ_CTX, success=False)

    # assert [7] is still stored, but [9] is not
    assert cpu_manager.lookup(to_key(7), _EMPTY_REQ_CTX) is LookupResult.HIT
    assert cpu_manager.lookup(to_key(9), _EMPTY_REQ_CTX) is LookupResult.MISS

    verify_events(
        cpu_manager.take_events(),
        expected_stores=({3, 4, 5}, {6, 7, 8}),
        expected_evictions=({4, 5, 2}, {8}, {9}),
    )


def test_prepare_load_preserves_key_order():
    """block_ids[i] must correspond to keys[i] (co-indexed invariant)."""
    manager = make_cpu_manager(num_blocks=4, cache_policy="lru")

    key_a, key_b, key_c = to_key(0), to_key(1), to_key(2)

    # Store all three keys and learn their block ID assignments
    store_output = manager.prepare_store([key_a, key_b, key_c], _EMPTY_REQ_CTX)
    assert store_output is not None
    assert isinstance(store_output.store_spec, CPULoadStoreSpec)
    key_to_block_id = {
        k: int(bid)
        for k, bid in zip(store_output.keys_to_store, store_output.store_spec.block_ids)
    }
    manager.complete_store([key_a, key_b, key_c], _EMPTY_REQ_CTX)

    # Forward order: [a, b, c]
    spec_fwd = manager.prepare_load([key_a, key_b, key_c], _EMPTY_REQ_CTX)
    assert isinstance(spec_fwd, CPULoadStoreSpec)
    assert [int(x) for x in spec_fwd.block_ids] == [
        key_to_block_id[key_a],
        key_to_block_id[key_b],
        key_to_block_id[key_c],
    ]
    manager.complete_load([key_a, key_b, key_c], _EMPTY_REQ_CTX)  # order irrelevant

    # Arbitrary permutation: [b, c, a]
    spec_perm = manager.prepare_load([key_b, key_c, key_a], _EMPTY_REQ_CTX)
    assert isinstance(spec_perm, CPULoadStoreSpec)
    assert [int(x) for x in spec_perm.block_ids] == [
        key_to_block_id[key_b],
        key_to_block_id[key_c],
        key_to_block_id[key_a],
    ]
    manager.complete_load([key_a, key_b, key_c], _EMPTY_REQ_CTX)  # order irrelevant


def test_store_and_load_specs_preserve_multi_group_allocation_order():
    manager = make_cpu_manager(
        num_blocks=3,
        enable_events=True,
        payload_bytes_by_group=(64, 128, 192),
        allocated_bytes_per_slot=256,
    )
    keys = [
        to_group_key(10, 2),
        to_group_key(11, 0),
        to_group_key(12, 1),
    ]

    store_output = manager.prepare_store(keys, make_req_context("producer"))
    assert store_output is not None
    assert isinstance(store_output.store_spec, CPULoadStoreSpec)
    store_spec = store_output.store_spec
    store_records = store_spec.allocation_records
    assert tuple(record.key for record in store_records) == tuple(keys)
    assert tuple(record.physical_slot for record in store_records) == tuple(
        int(block_id) for block_id in store_spec.block_ids
    )
    assert tuple(record.group_idx for record in store_records) == (2, 0, 1)
    assert tuple(record.payload_bytes for record in store_records) == (192, 64, 128)
    assert isinstance(store_records, tuple)
    with pytest.raises(AttributeError):
        store_spec.allocation_records = ()  # type: ignore[misc]

    manager.complete_store(keys, make_req_context("producer"))
    load_keys = [keys[1], keys[2], keys[0]]
    load_spec = manager.prepare_load(load_keys, make_req_context("consumer"))
    assert isinstance(load_spec, CPULoadStoreSpec)
    assert load_spec.allocation_records == tuple(
        manager._allocations[key] for key in load_keys
    )
    assert tuple(
        (record.key, record.physical_slot) for record in load_spec.allocation_records
    ) == tuple(
        (key, int(block_id)) for key, block_id in zip(load_keys, load_spec.block_ids)
    )
    manager.complete_load(load_keys, make_req_context("consumer"))


def test_cpu_load_store_spec_defaults_and_validates_allocation_records():
    assert CPULoadStoreSpec([3, 4]).allocation_records == ()

    manager = make_cpu_manager(num_blocks=1, enable_events=True)
    output = manager.prepare_store([to_key(1)], make_req_context("producer"))
    assert output is not None
    assert isinstance(output.store_spec, CPULoadStoreSpec)
    record = output.store_spec.allocation_records[0]

    spec = CPULoadStoreSpec([0], [record])
    assert spec.allocation_records == (record,)
    with pytest.raises(ValueError, match="match the number of block_ids"):
        CPULoadStoreSpec([0, 1], [record])


def test_allocation_ledger_tracks_capacity_reuse_and_group_bytes(monkeypatch):
    timestamps = iter((100, 200, 300))
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.manager.time.monotonic_ns",
        lambda: next(timestamps),
    )
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(128, 320),
        allocated_bytes_per_slot=512,
    )
    producer_params = {
        "offload_trace_file": "/tmp/ledger.jsonl",
        "offload_trace_id": "trace-1",
        "offload_run_id": "run-1",
        "offload_phase": "prefill",
        "offload_workflow_id": "workflow-1",
    }
    producer = make_req_context("producer", producer_params)
    old_key = to_group_key(1, 1)

    old_output = manager.prepare_store([old_key], producer)
    assert old_output is not None
    assert isinstance(old_output.store_spec, CPULoadStoreSpec)
    assert len(old_output.store_spec.allocation_records) == 1
    old_spec_record = old_output.store_spec.allocation_records[0]
    producer_params["offload_phase"] = "mutated"
    manager.complete_store([old_key], producer)

    stored = list(manager.take_events())
    assert len(stored) == 1
    assert stored[0].timestamp_ns == 100
    first_record = stored[0].allocation_records[0]
    assert first_record is old_spec_record
    assert first_record.key == old_key
    assert first_record.physical_slot == 0
    assert first_record.allocation_generation == 1
    assert first_record.group_idx == 1
    assert first_record.payload_bytes == 320
    assert first_record.allocated_bytes == 512
    assert first_record.producer.req_id == "producer"
    assert first_record.producer.trace_file == "/tmp/ledger.jsonl"
    assert first_record.producer.trace_id == "trace-1"
    assert first_record.producer.run_id == "run-1"
    assert first_record.producer.phase == "prefill"
    assert first_record.producer.workflow_id == "workflow-1"

    trigger = make_req_context("trigger", {"workflow_id": "wf-2"})
    new_key = to_group_key(2, 0)
    original_free = manager._free_block

    def check_capacity_event_before_free(block):
        assert manager.events is not None
        assert manager.events[-1].reason == "capacity"
        assert manager.events[-1].allocation_records == (first_record,)
        assert manager.events[-1].timestamp_ns == 200
        original_free(block)

    manager._free_block = check_capacity_event_before_free  # type: ignore[method-assign]
    output = manager.prepare_store([new_key], trigger)
    assert output is not None
    assert isinstance(output.store_spec, CPULoadStoreSpec)
    assert len(output.store_spec.allocation_records) == 1
    second_spec_record = output.store_spec.allocation_records[0]
    manager.complete_store([new_key], trigger)

    capacity, second_store = list(manager.take_events())
    assert capacity.timestamp_ns == 200
    assert second_store.timestamp_ns == 300
    assert capacity.timestamp_ns < second_store.timestamp_ns
    assert capacity.keys == [old_key]
    assert capacity.trigger_owner is not None
    assert capacity.trigger_owner.req_id == "trigger"
    second_record = second_store.allocation_records[0]
    assert second_record is second_spec_record
    assert second_record.physical_slot == first_record.physical_slot
    assert second_record.allocation_generation == 2
    assert second_record.group_idx == 0
    assert second_record.payload_bytes == 128
    assert second_record.allocated_bytes == 512
    assert old_output.store_spec.allocation_records == (first_record,)


def test_failed_store_cleanup_emits_record_and_advances_generation():
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(96,),
        allocated_bytes_per_slot=128,
    )
    failed_key = to_key(1)
    failed_owner = make_req_context("failed-producer", {"attempt": 1})

    manager.prepare_store([failed_key], failed_owner)
    failed_record = manager._allocations[failed_key]
    manager.complete_store([failed_key], failed_owner, success=False)

    events = list(manager.take_events())
    assert len(events) == 1
    cleanup = events[0]
    assert cleanup.removed
    assert cleanup.reason == "failed_store_cleanup"
    assert cleanup.allocation_records == (failed_record,)
    assert cleanup.trigger_owner is not None
    assert cleanup.trigger_owner.req_id == "failed-producer"
    assert failed_key not in manager._allocations

    replacement = to_key(2)
    manager.prepare_store([replacement], make_req_context("replacement"))
    replacement_record = manager._allocations[replacement]
    assert replacement_record.physical_slot == failed_record.physical_slot
    assert replacement_record.allocation_generation == 2


def test_allocation_ledger_marks_missing_byte_metadata_unknown():
    manager = make_cpu_manager(num_blocks=1, enable_events=True)
    key = to_key(1)

    manager.prepare_store([key], make_req_context("legacy-constructor"))
    manager.complete_store([key], make_req_context("legacy-constructor"))

    record = list(manager.take_events())[0].allocation_records[0]
    assert record.payload_bytes is None
    assert record.allocated_bytes is None


def test_strict_allocation_opens_and_failed_cleanup_close_exact_state(tmp_path):
    trace_file = tmp_path / "failed-cleanup.jsonl"
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(96,),
        allocated_bytes_per_slot=128,
    )
    context = make_strict_context(trace_file, req_id="producer")
    key = to_key(1)

    output = manager.prepare_store([key], context)
    assert output is not None
    record = output.store_spec.allocation_records[0]
    open_rows = read_lifecycle_rows(trace_file)

    assert [row["action"] for row in open_rows] == ["allocate", "map", "bind"]
    assert [row["byte_count"] for row in open_rows] == [128, 0, 0]
    assert [row["observed_byte_count"] for row in open_rows] == [128, 0, 0]
    assert open_rows[0]["event_id"] == record.allocate_event_id
    assert open_rows[0]["parent_event_id"] is None
    assert open_rows[1]["event_id"] == record.map_event_id
    assert open_rows[1]["parent_event_id"] == record.allocate_event_id
    assert open_rows[1]["mapping_id"] == record.mapping_id
    assert open_rows[1]["content_handle"] == record.content_handle
    assert open_rows[2]["event_id"] == record.request_bind_event_id
    assert open_rows[2]["parent_event_id"] == record.allocate_event_id
    assert open_rows[2]["binding_id"] == record.request_binding_id
    assert open_rows[2]["binding_kind"] == "request"

    manager.complete_store([key], context, success=False)
    rows = read_lifecycle_rows(trace_file)
    close_rows = rows[3:]
    assert [row["action"] for row in close_rows] == ["release", "unmap", "evict"]
    assert all(row["reason"] == "failed_store_cleanup" for row in close_rows)
    assert [row["byte_count"] for row in close_rows] == [0, 0, 128]
    assert close_rows[0]["parent_event_id"] == record.request_bind_event_id
    assert close_rows[1]["parent_event_id"] == record.map_event_id
    assert close_rows[2]["parent_event_id"] == record.allocate_event_id
    assert close_rows[2]["blocks"] == open_rows[0]["blocks"]
    assert key not in manager._allocations
    assert manager._free_list == [record.physical_slot]


def test_strict_capacity_reuse_closes_generation_before_next_open(tmp_path):
    trace_file = tmp_path / "capacity-reuse.jsonl"
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=80,
    )
    old_context = make_strict_context(trace_file, req_id="old-producer")
    new_context = make_strict_context(trace_file, req_id="new-producer")
    old_key = to_key(1)
    new_key = to_key(2)

    old_output = manager.prepare_store([old_key], old_context)
    assert old_output is not None
    old_record = old_output.store_spec.allocation_records[0]
    manager.complete_store([old_key], old_context)

    new_output = manager.prepare_store([new_key], new_context)
    assert new_output is not None
    new_record = new_output.store_spec.allocation_records[0]
    rows = read_lifecycle_rows(trace_file)

    assert [row["action"] for row in rows] == [
        "allocate",
        "map",
        "bind",
        "release",
        "unmap",
        "evict",
        "allocate",
        "map",
        "bind",
    ]
    assert all(row["reason"] == "capacity" for row in rows[3:6])
    assert rows[5]["parent_event_id"] == old_record.allocate_event_id
    assert rows[6]["event_id"] == new_record.allocate_event_id
    assert old_record.physical_slot == new_record.physical_slot
    assert old_record.allocation_generation == 1
    assert new_record.allocation_generation == 2


def test_strict_shared_load_has_independent_owner_binding(tmp_path):
    trace_file = tmp_path / "shared-load.jsonl"
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=64,
    )
    producer = make_strict_context(
        trace_file,
        req_id="producer",
        workflow_id="producer-workflow",
    )
    consumer = make_strict_context(
        trace_file,
        req_id="consumer",
        workflow_id="consumer-workflow",
    )
    key = to_key(1)
    output = manager.prepare_store([key], producer)
    assert output is not None
    allocation = output.store_spec.allocation_records[0]
    manager.complete_store([key], producer)

    manager.prepare_load([key], consumer)
    rows = read_lifecycle_rows(trace_file)
    owner_bind = rows[-1]
    assert owner_bind["action"] == "bind"
    assert owner_bind["request_id"] == "consumer"
    assert owner_bind["workflow_id"] == "consumer-workflow"
    assert owner_bind["parent_event_id"] == allocation.allocate_event_id
    assert owner_bind["binding_id"] != allocation.request_binding_id
    assert owner_bind["byte_count"] == owner_bind["observed_byte_count"] == 0

    manager.complete_load([key], consumer)
    owner_release = read_lifecycle_rows(trace_file)[-1]
    assert owner_release["action"] == "release"
    assert owner_release["request_id"] == "consumer"
    assert owner_release["parent_event_id"] == owner_bind["event_id"]
    assert owner_release["binding_id"] == owner_bind["binding_id"]
    assert owner_release["byte_count"] == 0
    assert manager._active_load_bindings == {}


def test_request_finished_releases_producer_before_later_allocation_removal(
    tmp_path,
):
    trace_file = tmp_path / "request-finished-before-removal.jsonl"
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=80,
    )
    producer = make_strict_context(
        trace_file,
        req_id="producer",
        workflow_id="producer-workflow",
    )
    consumer = make_strict_context(
        trace_file,
        req_id="consumer",
        workflow_id="consumer-workflow",
    )
    key = to_key(1)
    output = manager.prepare_store([key], producer)
    assert output is not None
    allocation = output.store_spec.allocation_records[0]

    manager.on_request_finished(producer)
    manager.on_request_finished(producer)

    rows_after_finish = read_lifecycle_rows(trace_file)
    producer_releases = [
        row
        for row in rows_after_finish
        if row["action"] == "release"
        and row["binding_id"] == allocation.request_binding_id
    ]
    assert len(producer_releases) == 1
    assert producer_releases[0]["reason"] == "request_finished"
    assert manager.lookup(key, consumer) is LookupResult.HIT_PENDING
    assert key in manager._allocations
    assert manager._allocations[key].producer_binding_released

    manager.complete_store([key], producer)
    assert manager.lookup(key, consumer) is LookupResult.HIT
    load_spec = manager.prepare_load([key], consumer)
    assert isinstance(load_spec, CPULoadStoreSpec)
    assert load_spec.allocation_records[0].physical_slot == allocation.physical_slot
    manager.complete_load([key], consumer)
    manager.reset_cache()

    rows = read_lifecycle_rows(trace_file)
    producer_release_index = rows.index(producer_releases[0])
    unmap_index = next(i for i, row in enumerate(rows) if row["action"] == "unmap")
    evict_index = next(i for i, row in enumerate(rows) if row["action"] == "evict")
    assert producer_release_index < unmap_index < evict_index
    assert (
        sum(
            row["action"] == "release"
            and row["binding_id"] == allocation.request_binding_id
            for row in rows
        )
        == 1
    )
    assert [row["action"] for row in rows] == [
        "allocate",
        "map",
        "bind",
        "release",
        "bind",
        "release",
        "unmap",
        "evict",
    ]


def test_failed_store_after_request_finished_does_not_release_producer_twice(
    tmp_path,
):
    trace_file = tmp_path / "request-finished-failed-store.jsonl"
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=80,
    )
    producer = make_strict_context(trace_file, req_id="producer")
    key = to_key(1)
    output = manager.prepare_store([key], producer)
    assert output is not None
    allocation = output.store_spec.allocation_records[0]

    manager.on_request_finished(producer)
    manager.complete_store([key], producer, success=False)

    rows = read_lifecycle_rows(trace_file)
    assert [row["action"] for row in rows] == [
        "allocate",
        "map",
        "bind",
        "release",
        "unmap",
        "evict",
    ]
    assert rows[3]["reason"] == "request_finished"
    assert all(row["reason"] == "failed_store_cleanup" for row in rows[4:])
    assert (
        sum(
            row["action"] == "release"
            and row["binding_id"] == allocation.request_binding_id
            for row in rows
        )
        == 1
    )
    assert key not in manager._allocations
    assert manager._free_list == [allocation.physical_slot]


def test_reset_releases_active_load_owner_before_allocation(tmp_path):
    trace_file = tmp_path / "reset-active-load.jsonl"
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=64,
    )
    producer = make_strict_context(trace_file, req_id="producer")
    consumer = make_strict_context(trace_file, req_id="consumer")
    key = to_key(1)
    manager.prepare_store([key], producer)
    manager.complete_store([key], producer)
    manager.prepare_load([key], consumer)

    manager.reset_cache()
    rows = read_lifecycle_rows(trace_file)

    assert [row["action"] for row in rows[-4:]] == [
        "release",
        "release",
        "unmap",
        "evict",
    ]
    assert rows[-4]["request_id"] == "consumer"
    assert rows[-3]["request_id"] == "producer"
    assert all(row["reason"] == "reset" for row in rows[-4:])
    assert manager._active_load_bindings == {}
    assert manager._allocations == {}


def test_strict_cpu_lifecycle_fails_closed_on_missing_identity_or_capture(tmp_path):
    key = to_key(1)
    missing_identity = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=64,
    )
    with pytest.raises(ValueError, match="trace_id"):
        missing_identity.prepare_store(
            [key],
            make_req_context(
                "strict",
                {
                    "offload_lifecycle_accounting": True,
                    "offload_trace_file": str(tmp_path / "missing.jsonl"),
                },
            ),
        )
    assert missing_identity._allocations == {}

    capture_disabled = make_cpu_manager(
        num_blocks=1,
        enable_events=False,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=64,
    )
    with pytest.raises(RuntimeError, match="requires manager event capture"):
        capture_disabled.prepare_store(
            [key], make_strict_context(tmp_path / "disabled.jsonl", req_id="strict")
        )


def test_cpu_load_rejects_strict_legacy_ownership_mix(tmp_path):
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=64,
    )
    key = to_key(1)
    legacy = make_req_context("legacy")
    manager.prepare_store([key], legacy)
    manager.complete_store([key], legacy)

    with pytest.raises(ValueError, match="cannot mix strict and legacy"):
        manager.prepare_load(
            [key], make_strict_context(tmp_path / "mixed.jsonl", req_id="strict")
        )
    assert manager._policy.get(key).ref_cnt == 0  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        (1, False),
        ("true", False),
        (None, False),
    ],
)
def test_request_snapshot_lifecycle_accounting_requires_literal_true(value, expected):
    context = make_req_context(
        "snapshot-owner",
        {
            "offload_trace_file": "/tmp/snapshot.jsonl",
            "offload_trace_id": "trace-snapshot",
            "offload_run_id": "run-snapshot",
            "offload_phase": "prefill",
            "offload_workflow_id": "workflow-snapshot",
            "offload_lifecycle_accounting": value,
        },
    )

    snapshot = CPUOffloadingManager._snapshot_req_context(context)

    assert snapshot.req_id == "snapshot-owner"
    assert snapshot.trace_file == "/tmp/snapshot.jsonl"
    assert snapshot.trace_id == "trace-snapshot"
    assert snapshot.run_id == "run-snapshot"
    assert snapshot.phase == "prefill"
    assert snapshot.workflow_id == "workflow-snapshot"
    assert snapshot.lifecycle_accounting is expected


@pytest.mark.parametrize("cache_policy", ["lru", "arc"])
@pytest.mark.parametrize("success", [True, False])
def test_store_deduplicates_keys_without_leaking_slots(cache_policy, success):
    manager = make_cpu_manager(
        num_blocks=2,
        cache_policy=cache_policy,
        enable_events=True,
    )
    key = to_key(1)

    output = manager.prepare_store([key, key], make_req_context("producer"))
    assert output is not None
    assert output.keys_to_store == [key]
    assert list(output.store_spec.block_ids) == [0]

    manager.complete_store([key, key], make_req_context("producer"), success=success)

    assert manager._num_allocated_blocks == 1
    events = list(manager.take_events())
    assert len(events) == 1
    assert events[0].keys == [key]
    assert len(events[0].allocation_records) == 1
    if success:
        assert key in manager._allocations
    else:
        assert key not in manager._allocations
        assert manager._free_list == [0]


@pytest.mark.parametrize("success", [True, False])
def test_events_disabled_ignores_unrelated_uncopyable_request_metadata(success):
    class Uncopyable:
        def __deepcopy__(self, memo):
            raise AssertionError("request metadata must not be copied")

    manager = make_cpu_manager(num_blocks=1, enable_events=False)
    key = to_key(1)
    context = make_req_context("producer", {"unrelated": Uncopyable()})

    output = manager.prepare_store([key], context)
    assert output is not None
    assert isinstance(output.store_spec, CPULoadStoreSpec)
    assert output.store_spec.allocation_records == ()
    manager.complete_store([key], context, success=success)

    assert manager._allocations == {}
    assert manager._slot_generations == [1]
    if success:
        assert manager._free_list == []
        load_spec = manager.prepare_load([key], context)
        assert isinstance(load_spec, CPULoadStoreSpec)
        assert load_spec.allocation_records == ()
        manager.complete_load([key], context)
    else:
        assert manager._free_list == [0]


def test_reset_emits_records_without_reusing_generation():
    manager = make_cpu_manager(
        num_blocks=1,
        enable_events=True,
        payload_bytes_by_group=(64,),
        allocated_bytes_per_slot=64,
    )
    old_key = to_key(1)
    manager.prepare_store([old_key], make_req_context("before-reset"))
    manager.complete_store([old_key], make_req_context("before-reset"))
    old_record = list(manager.take_events())[0].allocation_records[0]

    manager.reset_cache()

    reset_events = list(manager.take_events())
    assert len(reset_events) == 1
    reset_event = reset_events[0]
    assert reset_event.removed
    assert reset_event.reason == "reset"
    assert reset_event.trigger_owner is None
    assert reset_event.allocation_records == (old_record,)
    assert not manager._allocations

    new_key = to_key(2)
    manager.prepare_store([new_key], make_req_context("after-reset"))
    new_record = manager._allocations[new_key]
    assert new_record.physical_slot == old_record.physical_slot
    assert new_record.allocation_generation == 2


class TestARCPolicy:
    """Unit tests for CPUOffloadingManager with ARC eviction policy."""

    def _make_manager(
        self, num_blocks: int = 4, enable_events: bool = True
    ) -> tuple[CPUOffloadingManager, ARCCachePolicy]:
        manager = make_cpu_manager(
            num_blocks=num_blocks,
            cache_policy="arc",
            enable_events=enable_events,
        )
        policy = manager._policy
        assert isinstance(policy, ARCCachePolicy)
        return manager, policy

    def test_basic(self):
        """
        Tests CPUOffloadingManager with arc policy.
        Verifies that ARC handles store, load, and lookup operations correctly.
        """
        cpu_manager, arc_policy = self._make_manager()

        # prepare store [1, 2]
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([1, 2]), _EMPTY_REQ_CTX
        )
        verify_store_output(
            prepare_store_output,
            ExpectedPrepareStoreOutput(
                keys_to_store=[1, 2],
                store_block_ids=[0, 1],
                evicted_keys=[],
            ),
        )

        # lookup [1, 2] -> write in-flight, not yet ready
        assert cpu_manager.lookup(to_key(1), _EMPTY_REQ_CTX) is LookupResult.HIT_PENDING
        assert cpu_manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.HIT_PENDING

        # no events so far
        assert list(cpu_manager.take_events()) == []

        # complete store [1, 2]
        cpu_manager.complete_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
        verify_events(cpu_manager.take_events(), expected_stores=({1, 2},))

        # lookup [1, 2]
        assert cpu_manager.lookup(to_key(1), _EMPTY_REQ_CTX) is LookupResult.HIT
        assert cpu_manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.HIT
        assert cpu_manager.lookup(to_key(3), _EMPTY_REQ_CTX) is LookupResult.MISS

        # blocks should be in T1 (recent)
        assert len(arc_policy.t1) == 2
        assert len(arc_policy.t2) == 0

    def test_t1_to_t2_promotion(self):
        """
        Tests that accessing a block in T1 promotes it to T2 (frequent).
        This is a key feature of ARC's adaptive behavior.
        """
        cpu_manager, arc_policy = self._make_manager(enable_events=False)

        # store and complete block 1
        cpu_manager.prepare_store(to_keys([1]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([1]), _EMPTY_REQ_CTX)

        # block 1 starts in T1 (recent)
        assert to_keys([1])[0] in arc_policy.t1
        assert to_keys([1])[0] not in arc_policy.t2

        # touch block 1 (simulate second access)
        cpu_manager.touch(to_keys([1]), _EMPTY_REQ_CTX)

        # block 1 should now be in T2 (frequent)
        assert to_keys([1])[0] not in arc_policy.t1
        assert to_keys([1])[0] in arc_policy.t2

    def test_eviction_with_load(self):
        """
        Tests ARC eviction behavior similar to LRU test.
        Verifies that blocks being loaded (ref_cnt > 0) cannot be evicted.
        """
        cpu_manager, _ = self._make_manager()

        # prepare and complete store [1, 2, 3, 4]
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX
        )
        verify_store_output(
            prepare_store_output,
            ExpectedPrepareStoreOutput(
                keys_to_store=[1, 2, 3, 4],
                store_block_ids=[0, 1, 2, 3],
                evicted_keys=[],
            ),
        )
        cpu_manager.complete_store(to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX)

        # prepare load [2, 3] (increases ref_cnt)
        prepare_load_output = cpu_manager.prepare_load(to_keys([2, 3]), _EMPTY_REQ_CTX)
        verify_load_output(prepare_load_output, [1, 2])

        # prepare store [5, 6, 7] with [2, 3] being loaded
        # should fail because [2, 3] have ref_cnt > 0
        assert cpu_manager.prepare_store(to_keys([5, 6, 7]), _EMPTY_REQ_CTX) is None

        # complete load [2, 3]
        cpu_manager.complete_load(to_keys([2, 3]), _EMPTY_REQ_CTX)

        # now prepare store [5, 6, 7] should succeed
        # ARC will evict blocks one at a time from T1 as needed
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([5, 6, 7]), _EMPTY_REQ_CTX
        )
        assert prepare_store_output is not None
        # Should successfully evict enough blocks to make room (at least 1)
        assert len(prepare_store_output.evicted_keys) >= 1

    def test_adaptive_target(self):
        """
        Tests ARC's adaptive target adjustment via ghost lists.
        When a block in B1 (ghost list) is accessed, target_t1_size increases.
        When a block in B2 is accessed, target_t1_size decreases.
        """
        cpu_manager, arc_policy = self._make_manager(num_blocks=2, enable_events=False)

        # store blocks 1, 2 (fills cache)
        cpu_manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([1, 2]), _EMPTY_REQ_CTX)

        initial_target = arc_policy.target_t1_size

        # store block 3, evicting block 1 (moves to B1 ghost list)
        cpu_manager.prepare_store(to_keys([3]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([3]), _EMPTY_REQ_CTX)

        # block 1 should be in B1 (ghost list)
        assert to_keys([1])[0] in arc_policy.b1

        # touch block 1 (cache miss, but in B1)
        # this should increase target_t1_size (favor recency)
        cpu_manager.touch(to_keys([1]), _EMPTY_REQ_CTX)

        # target should have increased
        assert arc_policy.target_t1_size > initial_target

    def test_t1_t2_eviction_policy(self):
        """
        Tests that ARC evicts from T1 or T2 based on target_t1_size.
        If |T1| >= target_t1_size, evict from T1, otherwise from T2.
        """
        cpu_manager, arc_policy = self._make_manager(enable_events=False)

        # store blocks 1, 2, 3, 4
        cpu_manager.prepare_store(to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX)

        # promote blocks 3, 4 to T2 by touching them
        cpu_manager.touch(to_keys([3, 4]), _EMPTY_REQ_CTX)

        # now: T1 = {1, 2}, T2 = {3, 4}
        assert len(arc_policy.t1) == 2
        assert len(arc_policy.t2) == 2

        # set target_t1_size to prefer evicting from T1
        # (when |T1| >= target, evict from T1)
        arc_policy.target_t1_size = 1

        # store block 5, should evict from T1 (block 1, LRU in T1)
        output = cpu_manager.prepare_store(to_keys([5]), _EMPTY_REQ_CTX)
        assert output is not None
        assert to_keys([1]) == output.evicted_keys

        cpu_manager.complete_store(to_keys([5]), _EMPTY_REQ_CTX)

        # block 1 should be in B1 (ghost list)
        assert to_keys([1])[0] in arc_policy.b1
        # block 5 should be in T1
        assert to_keys([5])[0] in arc_policy.t1

    def test_ghost_list_bounds(self):
        """
        Tests that ghost lists (B1, B2) don't grow unbounded.
        They should be capped at cache_capacity.
        """
        cpu_manager, arc_policy = self._make_manager(num_blocks=2, enable_events=False)

        # fill cache with blocks 1, 2
        cpu_manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([1, 2]), _EMPTY_REQ_CTX)

        # store many blocks to fill ghost lists
        for i in range(3, 20):
            cpu_manager.prepare_store(to_keys([i]), _EMPTY_REQ_CTX)
            cpu_manager.complete_store(to_keys([i]), _EMPTY_REQ_CTX)

        # ghost lists should not exceed cache_capacity
        assert len(arc_policy.b1) <= arc_policy.cache_capacity
        assert len(arc_policy.b2) <= arc_policy.cache_capacity

    def test_touch_ordering(self):
        """
        Tests that touch() correctly updates access patterns.
        Similar to LRU test but verifies T1/T2 ordering.
        """
        cpu_manager, arc_policy = self._make_manager()

        # store blocks 1, 2, 3, 4
        cpu_manager.prepare_store(to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX)

        # promote 3, 4 to T2
        cpu_manager.touch(to_keys([3, 4]), _EMPTY_REQ_CTX)

        # T1 = {1, 2}, T2 = {3, 4}
        # touch [1, 3, 4] - should promote 1 to T2, and move 3,4 to end of T2
        cpu_manager.touch(to_keys([1, 3, 4]), _EMPTY_REQ_CTX)

        # T1 = {2}, T2 = {1, 3, 4} (in that order, with 4 most recent)
        assert len(arc_policy.t1) == 1
        assert len(arc_policy.t2) == 3

        # store block 5, should evict from T1 (block 2, only one in T1)
        prepare_store_output = cpu_manager.prepare_store(to_keys([5]), _EMPTY_REQ_CTX)
        verify_store_output(
            prepare_store_output,
            ExpectedPrepareStoreOutput(
                keys_to_store=[5],
                store_block_ids=[1],  # reuses block 2's storage
                evicted_keys=[2],
            ),
        )

    def test_failed_store(self):
        """
        Tests that failed store operations clean up correctly.
        Similar to LRU test but for ARC.
        """
        cpu_manager, arc_policy = self._make_manager()

        # store blocks 1, 2, 3, 4
        cpu_manager.prepare_store(to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([1, 2, 3, 4]), _EMPTY_REQ_CTX)

        # prepare store block 5 (will evict block 1)
        prepare_store_output = cpu_manager.prepare_store(to_keys([5]), _EMPTY_REQ_CTX)
        assert prepare_store_output is not None
        assert len(prepare_store_output.evicted_keys) == 1

        # complete store with failure
        cpu_manager.complete_store(to_keys([5]), _EMPTY_REQ_CTX, success=False)

        # block 5 should not be in cache
        assert cpu_manager.lookup(to_key(5), _EMPTY_REQ_CTX) is LookupResult.MISS
        # block 5 should not be in T1 or T2
        assert to_keys([5])[0] not in arc_policy.t1
        assert to_keys([5])[0] not in arc_policy.t2

        # evicted block should still be gone (in B1 ghost list)
        evicted_hash = prepare_store_output.evicted_keys[0]
        assert evicted_hash in arc_policy.b1

    def test_full_scenario(self):
        """
        Comprehensive test covering multiple ARC operations in sequence.
        Similar to the full LRU test but adapted for ARC behavior.
        """
        cpu_manager, arc_policy = self._make_manager()

        # store [1, 2]
        cpu_manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
        cpu_manager.complete_store(to_keys([1, 2]), _EMPTY_REQ_CTX)

        # store [3, 4, 5] -> evicts [1]
        prepare_store_output = cpu_manager.prepare_store(
            to_keys([3, 4, 5]), _EMPTY_REQ_CTX
        )
        assert prepare_store_output is not None
        assert len(prepare_store_output.evicted_keys) == 1
        cpu_manager.complete_store(to_keys([3, 4, 5]), _EMPTY_REQ_CTX)

        # promote some blocks to T2
        cpu_manager.touch(to_keys([2, 3]), _EMPTY_REQ_CTX)

        # T1 has {4, 5}, T2 has {2, 3}
        assert len(arc_policy.t1) == 2
        assert len(arc_policy.t2) == 2

        # store [6] -> should evict from T1 (4 is oldest in T1)
        prepare_store_output = cpu_manager.prepare_store(to_keys([6]), _EMPTY_REQ_CTX)
        assert prepare_store_output is not None
        cpu_manager.complete_store(to_keys([6]), _EMPTY_REQ_CTX)

        # verify blocks 2, 3 (in T2) are still present
        assert cpu_manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.HIT
        assert cpu_manager.lookup(to_key(3), _EMPTY_REQ_CTX) is LookupResult.HIT

        # verify events
        events = list(cpu_manager.take_events())
        assert len(events) > 0  # should have store and eviction events


def test_filter_reused_manager():
    """
    Tests CPUOffloadingManager reuse filtering (store_threshold=2).
    """
    manager = make_cpu_manager(
        num_blocks=4,
        cache_policy="lru",
        enable_events=True,
        store_threshold=2,
        max_tracker_size=3,
    )

    # Lookup [1, 2] -> 1st time, added to tracker but not eligible for store yet
    assert manager.lookup(to_key(1), _EMPTY_REQ_CTX) is LookupResult.MISS
    assert manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.MISS

    # prepare store [1, 2] -> should be filtered
    prepare_store_output = manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == []

    # Lookup [1] -> 2nd time, eligible now
    assert manager.lookup(to_key(1), _EMPTY_REQ_CTX) is LookupResult.MISS

    # prepare store [1, 2] -> [1] should be eligible, [2] should be filtered
    prepare_store_output = manager.prepare_store(to_keys([1, 2]), _EMPTY_REQ_CTX)
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == to_keys([1])

    # Lookup [3, 4] -> 1st time
    # (evicts [2] from tracker since max_size is 3 and tracker has [1])
    assert manager.lookup(to_key(3), _EMPTY_REQ_CTX) is LookupResult.MISS
    assert manager.lookup(to_key(4), _EMPTY_REQ_CTX) is LookupResult.MISS
    # Verify [2] was evicted from the tracker (tracker now has: [1], [3], [4])
    assert to_keys([2])[0] not in manager.counts

    # Lookup [2] again -> (this adds [2] back to the tracker as 1st time)
    assert manager.lookup(to_key(2), _EMPTY_REQ_CTX) is LookupResult.MISS
    # Verify [2] was re-added with count=1 (not eligible yet)
    assert manager.counts.get(to_keys([2])[0]) == 1

    # prepare store [2] -> should still be filtered out since count was reset
    prepare_store_output = manager.prepare_store(to_keys([2]), _EMPTY_REQ_CTX)
    assert prepare_store_output is not None
    assert prepare_store_output.keys_to_store == []

    manager.complete_store(to_keys([1]), _EMPTY_REQ_CTX)


def test_evictable_cache_block_count():
    """
    Verifies _num_evictable_cache_blocks is maintained correctly through the
    full store/load lifecycle, eviction, failed stores, concurrent loads,
    reset_cache, and the early-exit fast path in prepare_store.
    """
    manager = make_cpu_manager(num_blocks=4, cache_policy="lru")

    # Initially no blocks allocated.
    assert manager._num_evictable_cache_blocks == 0

    # Initial cache state [x, x, x, x]

    # We get 3 blocks from the cache.
    manager.prepare_store(to_keys([1, 2, 3]), _EMPTY_REQ_CTX)
    # cache state [1', 2', 3', x] <- 1', 2', 3' are actively being used.
    assert manager._num_evictable_cache_blocks == 0

    # Completing stores makes them idle.
    manager.complete_store(to_keys([1, 2, 3]), _EMPTY_REQ_CTX)
    # cache state [1, 2, 3, x] <- 1, 2, 3 blocks are idle.
    assert manager._num_evictable_cache_blocks == 3

    # prepare_load pins a block: idle count decrements once even if the
    # same block is loaded by two concurrent callers.
    manager.prepare_load(to_keys([1]), _EMPTY_REQ_CTX)
    # cache state [1', 2, 3, x] <- 2, 3 blocks are idle.
    assert manager._num_evictable_cache_blocks == 2
    manager.prepare_load(to_keys([1]), _EMPTY_REQ_CTX)  # 2nd concurrent load
    # cache state [1', 2, 3, x] <- 2, 3 blocks are idle.
    assert manager._num_evictable_cache_blocks == 2  # no double-decrement

    # First complete_load does not restore idle (ref_cnt still 1).
    manager.complete_load(to_keys([1]), _EMPTY_REQ_CTX)
    # cache state [1', 2, 3, x] <- 2, 3 blocks are idle.
    assert manager._num_evictable_cache_blocks == 2
    # Second complete_load drops ref_cnt to 0 -> block becomes idle again.
    manager.complete_load(to_keys([1]), _EMPTY_REQ_CTX)
    # cache state [1, 2, 3, x] <- 1, 2, 3 blocks are idle.
    assert manager._num_evictable_cache_blocks == 3

    # Eviction decrements idle count.
    # Cache has 3 stored blocks and 1 free slot. Storing 3 new keys needs 2 eviction.
    manager.prepare_store(to_keys([4, 5, 6]), _EMPTY_REQ_CTX)
    # cache state [1, 4', 5', 6'] <- block 1 is idle
    assert manager._num_evictable_cache_blocks == 1

    # Failed store does not increment idle count (block discarded from cache).
    manager.complete_store(to_keys([4, 5, 6]), _EMPTY_REQ_CTX, success=False)
    # cache state [1, x, x, x] <- block 1 is idle. Other returned to cache.
    assert manager._num_evictable_cache_blocks == 1

    # reset_cache zeroes the count unconditionally.
    manager.reset_cache()
    # cache state [x, x, x, x]
    assert manager._num_evictable_cache_blocks == 0

    # setup 3 blocks with loads so idle count drops to 0.
    manager.prepare_store(to_keys([10, 11, 12]), _EMPTY_REQ_CTX)
    manager.complete_store(to_keys([10, 11, 12]), _EMPTY_REQ_CTX)
    manager.prepare_load(to_keys([10, 11, 12]), _EMPTY_REQ_CTX)
    # cache state [10', 11', 12', x]
    assert manager._num_evictable_cache_blocks == 0

    # prepare_store requiring eviction must return None immediately (fast exit).
    # Spy on policy.evict to confirm the fast path short-circuits before calling it.
    evict_called = False
    original_evict = manager._policy.evict

    def spy_evict(*args, **kwargs):
        nonlocal evict_called
        evict_called = True
        return original_evict(*args, **kwargs)

    manager._policy.evict = spy_evict  # type: ignore[method-assign]
    # cache state [10', 11', 12', x] <- cannot evict anything
    assert manager.prepare_store(to_keys([14, 15]), _EMPTY_REQ_CTX) is None
    assert not evict_called, (
        "_num_evictable_cache_blocks==0 should short-circuit before evict()"
    )

    # After releasing the loads, eviction becomes possible again.
    manager.complete_load(to_keys([10, 11, 12]), _EMPTY_REQ_CTX)
    # cache state [10, 11, 12, x] <- 10, 11, 12 are idle
    assert manager._num_evictable_cache_blocks == 3
    assert manager.prepare_store(to_keys([14, 15]), _EMPTY_REQ_CTX) is not None
    # cache state [10, 11, 14', 15'] <- 10, 11 are idle
    assert manager._num_evictable_cache_blocks == 2
    manager.complete_store(to_keys([14, 15]), _EMPTY_REQ_CTX)
    # cache state [10, 11, 14, 15] <- all blocks idle
    assert manager._num_evictable_cache_blocks == 4
