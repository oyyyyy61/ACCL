# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)

pytestmark = pytest.mark.cpu_test


def _request(
    request_id: str,
    *,
    trace_file=None,
    accounting: object = False,
    workflow_id: str = "workflow-1",
):
    resolved_trace_file = (
        str(trace_file)
        if trace_file is not None
        else f"/tmp/{request_id}-gpu-lifecycle.jsonl"
    )
    return SimpleNamespace(
        request_id=request_id,
        ownership_epoch=0,
        offload_owner="agent-1",
        stream_prefill_session_id=None,
        kv_transfer_params={
            "offload_lifecycle_accounting": accounting,
            "offload_trace_file": resolved_trace_file,
            "offload_trace_id": "trace-1",
            "offload_run_id": "run-1",
            "offload_phase": "candidate",
            "offload_workflow_id": workflow_id,
        },
    )


def _manager(*, enable_gpu_lifecycle_records: bool) -> KVCacheManager:
    specs = (
        FullAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
        FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=2,
            dtype=torch.float32,
        ),
    )
    config = KVCacheConfig(
        num_blocks=6,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([f"layer-{idx}"], spec) for idx, spec in enumerate(specs)
        ],
    )
    return KVCacheManager(
        kv_cache_config=config,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_caching=False,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_gpu_lifecycle_records=enable_gpu_lifecycle_records,
    )


@pytest.mark.parametrize(
    "extra_config, expected",
    [
        ({"lifecycle_accounting_enabled": True}, True),
        ({"lifecycle_accounting_enabled": False}, False),
        ({"lifecycle_accounting_enabled": 1}, False),
        ({"lifecycle_accounting_enabled": "true"}, False),
        ({}, False),
    ],
)
def test_scheduler_lifecycle_config_requires_literal_bool(extra_config, expected):
    config = SimpleNamespace(kv_connector_extra_config=extra_config)
    assert Scheduler._gpu_lifecycle_accounting_is_enabled(config) is expected


def test_default_manager_has_no_allocation_audit_indexes():
    manager = _manager(enable_gpu_lifecycle_records=False)
    pool = manager.block_pool

    assert manager._gpu_group_page_sizes == ()
    assert pool._released_allocation_generations is None
    assert pool._slot_content_handles is None
    assert pool._request_allocation_bindings is None
    assert pool._allocation_producer_bindings is None

    enabled = _manager(enable_gpu_lifecycle_records=True)
    assert enabled._gpu_group_page_sizes == tuple(
        group.kv_cache_spec.page_size_bytes
        for group in enabled.kv_cache_config.kv_cache_groups
    )
    assert enabled.block_pool._request_allocation_bindings == {}
    assert enabled.block_pool._allocation_producer_bindings == {}


def test_request_bindings_release_once_and_keep_first_producer():
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=False,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    block = pool.get_new_blocks(1)[0]
    first = _request("request-1", accounting=True)
    second = _request("request-2", accounting=True, workflow_id="workflow-2")

    pool.sync_request_bindings(first, ([block],), reason="allocation")
    pool.touch([block])
    pool.sync_request_bindings(second, ([block],), reason="prefix_hit")
    pool.sync_request_bindings(first, ([],), reason="request_free")
    pool.sync_request_bindings(first, ([],), reason="request_free")
    pool.sync_request_bindings(second, ([],), reason="request_free")
    pool.free_blocks([block])
    pool.free_blocks([block])
    replacement = pool.get_new_blocks(1)[0]

    records = pool.take_gpu_lifecycle_records()
    allocations = [record for record in records if record.action == "allocate"]
    binds = [
        record
        for record in records
        if record.action == "bind" and record.binding_kind == "request"
    ]
    releases = [record for record in records if record.event == "owner_released"]
    physical = [record for record in records if record.event == "physical_released"]
    assert len(allocations) == 1
    assert len(binds) == 2
    assert all(record.parent_event_id == allocations[0].event_id for record in binds)
    assert [record.bindings[0].owner_snapshot.request_id for record in releases] == [
        "request-1",
        "request-2",
    ]
    assert len(physical) == 1
    assert physical[0].bindings[0].owner_snapshot.request_id == "request-1"
    assert physical[0].parent_event_id == allocations[0].event_id
    assert replacement is block
    assert pool.allocation_generations[block.block_id] == 2
    assert pool.get_request_bindings("request-1") == ()
    assert pool.get_request_bindings("request-2") == ()


def test_shared_allocation_cannot_cross_lifecycle_runs():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=False,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    block = pool.get_new_blocks(1)[0]
    first = _request("request-1", accounting=True)
    second = _request("request-2", accounting=True)
    second.kv_transfer_params["offload_run_id"] = "run-2"

    pool.sync_request_bindings(first, ([block],), reason="allocation")
    with pytest.raises(
        ValueError, match="shared GPU allocation crossed lifecycle run or phase"
    ):
        pool.sync_request_bindings(second, ([block],), reason="prefix_hit")


def test_skipped_null_blocks_incrementally_release_bindings():
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=False,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    blocks = pool.get_new_blocks(2)
    request = _request("request-1", accounting=True)
    grouped = [blocks[0], blocks[1]]
    pool.sync_request_bindings(request, (grouped,), reason="before_skipped_blocks")

    grouped[0] = pool.null_block
    pool.sync_request_bindings(request, (grouped,), reason="skipped_blocks")
    (remaining,) = pool.get_request_bindings(request.request_id)
    assert remaining.physical_slot == blocks[1].block_id

    grouped[1] = pool.null_block
    pool.sync_request_bindings(request, (grouped,), reason="skipped_blocks")
    assert pool.get_request_bindings(request.request_id) == ()
    releases = [
        record
        for record in pool.gpu_lifecycle_records
        if record.event == "owner_released" and record.reason == "skipped_blocks"
    ]
    assert [record.physical_slot for record in releases] == [
        blocks[0].block_id,
        blocks[1].block_id,
    ]


def test_request_rebind_uses_a_new_binding_generation():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=False,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request("request-1", accounting=True)
    block = pool.get_new_blocks(1)[0]

    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.sync_request_bindings(request, ([],), reason="preempt")
    pool.sync_request_bindings(request, ([block],), reason="resume")
    pool.sync_request_bindings(request, ([],), reason="request_free")

    request_binds = [
        record
        for record in pool.gpu_lifecycle_records
        if record.action == "bind" and record.binding_kind == "request"
    ]
    request_releases = [
        record
        for record in pool.gpu_lifecycle_records
        if record.action == "release" and record.binding_kind == "request"
    ]
    assert len(request_binds) == len(request_releases) == 2
    assert len({record.binding_id for record in request_binds}) == 2
    assert len({record.event_id for record in request_binds + request_releases}) == 4
    assert request_releases[0].parent_event_id == request_binds[0].event_id
    assert request_releases[1].parent_event_id == request_binds[1].event_id


@pytest.mark.parametrize("deferred", [False, True])
def test_manager_free_paths_bind_then_release_every_allocation(deferred):
    manager = _manager(enable_gpu_lifecycle_records=True)
    pool = manager.block_pool
    request = _request("request-1", accounting=True)
    block = pool.get_new_blocks(1)[0]
    manager.coordinator.single_type_managers[0].req_to_blocks[request.request_id] = [
        block
    ]

    if deferred:
        popped = manager.pop_blocks_for_free(request)
        assert popped == [block]
        pool.free_blocks(reversed(popped))
    else:
        manager.free(request)

    releases = [
        record
        for record in pool.gpu_lifecycle_records
        if record.event == "owner_released"
    ]
    assert len(releases) == 1
    assert releases[0].bindings[0].physical_slot == block.block_id
    assert releases[0].bindings[0].allocation_generation == 1
    assert pool.get_request_bindings(request.request_id) == ()


def test_take_events_writes_exact_group_bytes_and_drains_records(tmp_path):
    manager = _manager(enable_gpu_lifecycle_records=True)
    pool = manager.block_pool
    trace_file = tmp_path / "gpu-lifecycle.jsonl"
    request = _request("request-1", trace_file=trace_file, accounting=True)
    block = pool.get_new_blocks(1)[0]

    pool.sync_request_bindings(request, ([], [block]), reason="allocation")
    pool.sync_request_bindings(request, ([], []), reason="request_free")
    pool.free_blocks([block])
    pool.get_new_blocks(1)
    manager.take_events()

    rows = [
        json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["action"] for row in rows] == [
        "allocate",
        "bind",
        "release",
        "evict",
    ]
    assert all(row["status"] == "completed" for row in rows)
    assert rows[1]["binding_kind"] == rows[2]["binding_kind"] == "request"
    assert rows[2]["parent_event_id"] == rows[1]["event_id"]
    assert rows[3]["parent_event_id"] == rows[0]["event_id"]
    assert rows[1]["byte_count"] == rows[2]["byte_count"] == 0
    assert all(row["blocks"][0]["allocation_generation"] == 1 for row in rows)
    expected_bytes = manager.kv_cache_config.kv_cache_groups[
        1
    ].kv_cache_spec.page_size_bytes
    assert rows[0]["byte_count"] == rows[3]["byte_count"] == expected_bytes
    assert rows[0]["observed_byte_count"] == expected_bytes
    assert rows[3]["observed_byte_count"] == expected_bytes
    assert rows[3]["blocks"] == [
        {
            "allocation_generation": 1,
            "block_id": f"gpu:{block.block_id}",
            "byte_count": expected_bytes,
            "identity_kind": "physical_slot",
        }
    ]
    assert all(row["group_idx"] == 1 for row in rows)
    assert all(row["timestamp_ns"] > 0 for row in rows)
    assert pool.gpu_lifecycle_records == []

    manager.take_events()
    assert len(trace_file.read_text(encoding="utf-8").splitlines()) == 4


def test_two_groups_use_distinct_slots_and_group_aligned_capacity(tmp_path):
    manager = _manager(enable_gpu_lifecycle_records=True)
    pool = manager.block_pool
    trace_file = tmp_path / "multi-group.jsonl"
    request = _request("request-1", trace_file=trace_file, accounting=True)
    grouped_blocks = manager.coordinator.allocate_new_blocks(
        request.request_id,
        num_tokens=16,
        num_tokens_main_model=16,
    )
    assert len(grouped_blocks) == 2
    assert all(len(group) == 1 for group in grouped_blocks)
    assert grouped_blocks[0][0].block_id != grouped_blocks[1][0].block_id

    pool.sync_request_bindings(request, grouped_blocks, reason="allocation")
    pool.sync_request_bindings(
        request,
        manager.empty_kv_cache_blocks.blocks,
        reason="request_free",
    )
    manager.coordinator.free(request.request_id)
    manager.close_lifecycle_run()

    rows = [
        json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    allocations = [row for row in rows if row["action"] == "allocate"]
    evictions = [row for row in rows if row["action"] == "evict"]
    assert {row["group_idx"] for row in allocations} == {0, 1}
    assert len({row["physical_slot"] for row in allocations}) == 2
    expected_page_sizes = {
        group_idx: group.kv_cache_spec.page_size_bytes
        for group_idx, group in enumerate(manager.kv_cache_config.kv_cache_groups)
    }
    assert {
        row["group_idx"]: row["byte_count"] for row in allocations
    } == expected_page_sizes
    allocations_by_group = {row["group_idx"]: row for row in allocations}
    assert {
        row["group_idx"]: row["byte_count"] for row in evictions
    } == expected_page_sizes
    assert all(
        row["parent_event_id"] == allocations_by_group[row["group_idx"]]["event_id"]
        for row in evictions
    )


def test_strict_owner_with_incomplete_identity_fails_closed(tmp_path):
    manager = _manager(enable_gpu_lifecycle_records=True)
    pool = manager.block_pool
    trace_file = tmp_path / "incomplete.jsonl"
    request = _request("request-1", trace_file=trace_file, accounting=True)
    request.kv_transfer_params.pop("offload_phase")
    block = pool.get_new_blocks(1)[0]
    with pytest.raises(ValueError, match="offload_phase"):
        pool.sync_request_bindings(request, ([block], []), reason="allocation")
    assert not trace_file.exists()
    assert pool.gpu_lifecycle_records == []


def test_ttl_expiry_uses_positive_physical_generation(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    manager = _manager(enable_gpu_lifecycle_records=True)
    pool = manager.block_pool
    trace_file = tmp_path / "expiry.jsonl"
    request = _request("request-1", trace_file=trace_file, accounting=True)
    request.block_hashes = [BlockHash(b"content-1")]
    request.kv_transfer_params.update(
        {
            "kv_policy_scope": "ttl_only",
            "kv_segments": [
                {
                    "segment_id": "segment-0",
                    "task_tier": "l0",
                    "ttl_state": "ttl_protected",
                    "ttl_duration": 50.0,
                }
            ],
            "kv_policy_intents": [
                {
                    "action": "keep_gpu_protected",
                    "segment_id": "segment-0",
                    "logical_block_ids": [0],
                }
            ],
        }
    )
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block], []), reason="allocation")
    request.offload_owner = None
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    (protection,) = pool.get_ttl_protections()
    assert protection.owner_snapshot.offload_owner == "agent-1"
    assert protection.allocation_binding is not None
    assert protection.allocation_binding.owner_snapshot == protection.owner_snapshot

    clock[0] = 100.051
    assert pool.get_ttl_protections() == ()
    pool.free_blocks([block])
    pool.close_lifecycle_run(run_id="run-1", phase="candidate")
    manager.take_events()

    rows = [
        json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    lease_rows = [row for row in rows if row["action"] == "lease"]
    assert [row["status"] for row in lease_rows] == ["scheduled", "completed"]
    assert lease_rows[1]["parent_event_id"] == lease_rows[0]["event_id"]
    assert lease_rows[1]["reason"] == "deadline_elapsed"
    assert all(row["byte_count"] == 0 for row in lease_rows)
    assert all(row["blocks"][0]["allocation_generation"] == 1 for row in lease_rows)
    retention_rows = [
        row
        for row in rows
        if row["binding_kind"] == "workflow_retention"
        and row["action"] in {"bind", "release"}
    ]
    assert [row["action"] for row in retention_rows] == ["bind", "release"]
    assert retention_rows[1]["parent_event_id"] == retention_rows[0]["event_id"]


def test_deferred_refresh_uses_detached_binding_snapshot(monkeypatch, tmp_path):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    manager = _manager(enable_gpu_lifecycle_records=True)
    pool = manager.block_pool
    trace_file = tmp_path / "deferred-expiry.jsonl"
    request = _request("request-1", trace_file=trace_file, accounting=True)
    request.block_hashes = [BlockHash(b"deferred-content")]
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block], []), reason="allocation")
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    allocation_bindings = pool.get_request_bindings(request.request_id)
    pool.sync_request_bindings(request, ([], []), reason="deferred_free")
    assert pool.get_request_bindings(request.request_id) == ()

    request.offload_owner = None
    request.kv_transfer_params.update(
        {
            "kv_policy_scope": "ttl_only",
            "kv_segments": [
                {
                    "segment_id": "deferred-segment",
                    "task_tier": "l0",
                    "ttl_state": "ttl_protected",
                    "ttl_duration": 50.0,
                }
            ],
            "kv_policy_intents": [
                {
                    "action": "keep_gpu_protected",
                    "segment_id": "deferred-segment",
                    "logical_block_ids": [0],
                }
            ],
        }
    )
    manager.refresh_ttl_protection(
        request,
        ([block], []),
        allocation_bindings,
    )
    (protection,) = pool.get_ttl_protections()
    assert protection.allocation_binding == allocation_bindings[0]
    assert protection.owner_snapshot.offload_owner == "agent-1"

    clock[0] = 100.051
    assert pool.get_ttl_protections() == ()
    pool.free_blocks([block])
    pool.close_lifecycle_run(run_id="run-1", phase="candidate")
    manager.take_events()
    rows = [
        json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    assert [(row["action"], row["status"]) for row in rows] == [
        ("allocate", "completed"),
        ("bind", "completed"),
        ("map", "completed"),
        ("release", "completed"),
        ("bind", "completed"),
        ("lease", "scheduled"),
        ("lease", "completed"),
        ("release", "completed"),
        ("unmap", "completed"),
        ("evict", "completed"),
    ]
    event_ids = [row["event_id"] for row in rows]
    assert len(event_ids) == len(set(event_ids))
    assert all(len(row["blocks"]) == 1 for row in rows)
    assert all(
        row["byte_count"] == 0
        for row in rows
        if row["action"] in {"map", "unmap", "bind", "release", "lease"}
    )

    (
        allocation,
        request_bind,
        mapping,
        request_release,
        retention_bind,
        lease_scheduled,
        lease_completed,
        retention_release,
        unmapping,
        eviction,
    ) = rows
    assert request_bind["parent_event_id"] == allocation["event_id"]
    assert mapping["parent_event_id"] == allocation["event_id"]
    assert request_release["parent_event_id"] == request_bind["event_id"]
    assert retention_bind["parent_event_id"] == allocation["event_id"]
    assert lease_scheduled["parent_event_id"] == retention_bind["event_id"]
    assert lease_completed["parent_event_id"] == lease_scheduled["event_id"]
    assert retention_release["parent_event_id"] == retention_bind["event_id"]
    assert unmapping["parent_event_id"] == mapping["event_id"]
    assert eviction["parent_event_id"] == allocation["event_id"]
    request_release = next(
        row
        for row in rows
        if row["action"] == "release" and row["binding_kind"] == "request"
    )
    retention_bind = next(
        row
        for row in rows
        if row["action"] == "bind" and row["binding_kind"] == "workflow_retention"
    )
    assert request_release["timestamp_ns"] <= retention_bind["timestamp_ns"]
    assert all(row["blocks"][0]["allocation_generation"] == 1 for row in rows)
    assert [row["action"] for row in rows[-2:]] == ["unmap", "evict"]


def test_scheduler_terminal_deferred_free_without_blocks_closes_workflow():
    request = _request("request-1", accounting=True)
    request.kv_transfer_params["offload_workflow_terminal"] = True
    request.last_sched_seq = 2

    scheduler = object.__new__(Scheduler)
    scheduler.defer_block_free = True
    scheduler.processed_step_seq = 1
    scheduler.sched_step_seq = 2
    scheduler.deferred_frees = deque()
    scheduler.kv_cache_manager = MagicMock()
    scheduler.kv_cache_manager.coordinator.get_blocks.return_value = ([],)
    scheduler.kv_cache_manager.block_pool.get_request_bindings.return_value = ()
    scheduler.kv_cache_manager.pop_blocks_for_free.return_value = []
    scheduler.kv_cache_manager.block_pool._is_workflow_terminal.return_value = True

    Scheduler._free_request_blocks(scheduler, request)

    scheduler.kv_cache_manager.block_pool.close_workflow_lifecycle.assert_called_once_with(
        request
    )
    assert not scheduler.deferred_frees


def test_scheduler_deferred_drain_forwards_binding_snapshot():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=False,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request("request-1")
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    bindings = pool.get_request_bindings(request.request_id)
    grouped_blocks = ([block],)

    scheduler = object.__new__(Scheduler)
    scheduler.processed_step_seq = 1
    scheduler.deferred_frees = deque([(1, request, grouped_blocks, [block], bindings)])
    scheduler.kv_cache_manager = MagicMock()
    Scheduler._drain_deferred_frees(scheduler)

    scheduler.kv_cache_manager.refresh_ttl_protection.assert_called_once_with(
        request,
        grouped_blocks,
        bindings,
    )
    assert not scheduler.deferred_frees
