# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash


def _request(
    *,
    protected_blocks: list[int],
    ttl_duration: float | None = None,
    scope: str = "ttl_only",
    request_id: str = "request-1",
    workflow_id: str | None = None,
    offload_trace_file: str | None = None,
    offload_run_id: str | None = None,
    offload_phase: str | None = None,
    accounting: bool = False,
):
    if accounting:
        workflow_id = workflow_id or "workflow-1"
        offload_trace_file = offload_trace_file or f"/tmp/{request_id}-ttl.jsonl"
        offload_run_id = offload_run_id or "run-1"
        offload_phase = offload_phase or "candidate"
    segments = []
    intents = []
    for block_id in protected_blocks:
        segment_id = f"segment-{block_id}"
        segments.append(
            {
                "segment_id": segment_id,
                "logical_block_range": [block_id, block_id + 1],
                "task_tier": "l0",
                "ttl_state": "ttl_protected",
                "ttl_duration": ttl_duration,
            }
        )
        intents.append(
            {
                "action": "keep_gpu_protected",
                "segment_id": segment_id,
                "logical_block_ids": [block_id],
            }
        )
    return SimpleNamespace(
        request_id=request_id,
        ownership_epoch=0,
        offload_owner=None,
        stream_prefill_session_id=None,
        all_token_ids=list(range(128)),
        block_hashes=[BlockHash(bytes([idx + 1])) for idx in range(8)],
        lora_request=None,
        mm_features=[],
        cache_salt=None,
        prompt_embeds=None,
        _prompt_embeds_per_block_hashes={},
        kv_transfer_params={
            "kv_policy_scope": scope,
            "kv_segments": segments,
            "kv_policy_intents": intents,
            "offload_workflow_id": workflow_id,
            "offload_trace_id": f"trace-{request_id}",
            "offload_trace_file": offload_trace_file,
            "offload_run_id": offload_run_id,
            "offload_phase": offload_phase,
            "offload_lifecycle_accounting": accounting,
        },
    )


def test_ttl_prefix_cache_retention_skips_protected_evictable_block():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=_request(protected_blocks=[0]),
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks(blocks)

    allocated = pool.get_new_blocks(2)

    assert [block.block_id for block in allocated] == [3, 2]
    assert blocks[0].block_id == 1
    assert pool.blocks[1].ref_cnt == 0
    assert pool.ttl_retention_stats["skipped_evict_blocks"] >= 1
    assert pool.ttl_retention_stats["forced_evict_blocks"] == 0


def test_ttl_prefix_cache_retention_falls_back_when_all_candidates_protected():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        enable_gpu_lifecycle_records=True,
    )
    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=_request(protected_blocks=[0, 1]),
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks(blocks)

    allocated = pool.get_new_blocks(2)

    assert [block.block_id for block in allocated] == [1, 2]
    assert pool.ttl_retention_stats["forced_evict_blocks"] == 2
    forced_releases = [
        record
        for record in pool.gpu_lifecycle_records
        if record.event == "physical_released"
        and record.reason == "forced_before_deadline"
    ]
    assert forced_releases == []


def test_ttl_prefix_cache_retention_accepts_full_policy_scope():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        enable_gpu_lifecycle_records=True,
    )
    blocks = pool.get_new_blocks(1)
    pool.cache_full_blocks(
        request=_request(protected_blocks=[0], scope="full"),
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )

    assert pool.ttl_retention_stats["registered_blocks"] == 1


def test_ttl_prefix_cache_retention_expires(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        enable_gpu_lifecycle_records=True,
    )
    blocks = pool.get_new_blocks(1)
    pool.cache_full_blocks(
        request=_request(protected_blocks=[0], ttl_duration=50.0),
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks(blocks)

    assert pool.get_ttl_retention_snapshot()["active_protected_hashes"] == 1
    clock[0] = 100.051
    snapshot = pool.get_ttl_retention_snapshot()
    pool.get_ttl_retention_snapshot()

    assert snapshot["active_protected_hashes"] == 0
    assert snapshot["expired_blocks"] == 1
    assert pool.gpu_lifecycle_records == []


def test_on_time_arrival_claim_bridges_original_deadline(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    request = _request(
        protected_blocks=[0], ttl_duration=20.0, request_id="parent-claim"
    )
    block = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks([block])
    clock[0] = 100.010

    claimed = pool.claim_ttl_protections_for_arrival(
        "parent-claim", max_hold_ms=500.0
    )
    clock[0] = 100.100
    snapshot = pool.get_ttl_retention_snapshot()
    released = pool.release_ttl_arrival_claim("parent-claim")

    assert claimed == 1
    assert snapshot["active_protected_hashes"] == 1
    assert released == 1
    assert pool.get_ttl_protections() == ()
    assert pool.ttl_retention_stats["arrival_claimed_blocks"] == 1
    assert pool.ttl_retention_stats["arrival_claim_released_blocks"] == 1


def test_late_arrival_cannot_claim_expired_protection(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    request = _request(
        protected_blocks=[0], ttl_duration=20.0, request_id="parent-late"
    )
    block = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks([block])
    clock[0] = 100.021

    claimed = pool.claim_ttl_protections_for_arrival(
        "parent-late", max_hold_ms=500.0
    )

    assert claimed == 0
    assert pool.get_ttl_protections() == ()
    assert pool.ttl_retention_stats["expired_blocks"] == 1


def test_arrival_claim_has_bounded_deadline(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    request = _request(
        protected_blocks=[0], ttl_duration=20.0, request_id="parent-bounded"
    )
    block = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks([block])
    clock[0] = 100.010
    assert pool.claim_ttl_protections_for_arrival(
        "parent-bounded", max_hold_ms=50.0
    ) == 1
    clock[0] = 100.061

    assert pool.get_ttl_protections() == ()
    assert pool.ttl_retention_stats["expired_blocks"] == 1


def test_ttl_refresh_starts_expiry_at_request_completion(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    request = _request(protected_blocks=[0], ttl_duration=50.0)
    blocks = pool.get_new_blocks(1)
    pool.cache_full_blocks(
        request=request,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    clock[0] = 100.040
    pool.refresh_ttl_protection(request, (blocks,))
    pool.free_blocks(blocks)
    clock[0] = 100.060

    assert pool.get_ttl_retention_snapshot()["active_protected_hashes"] == 1
    assert pool.ttl_retention_stats["refreshed_blocks"] == 1


def test_ttl_refresh_after_deadline_records_expiry_before_reprotect(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(protected_blocks=[0], ttl_duration=10.0)
    block = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    clock[0] = 100.020

    pool.refresh_ttl_protection(request, ([block],))
    pool.get_ttl_retention_snapshot()

    assert pool.ttl_retention_stats["expired_blocks"] == 1
    assert len(pool.get_ttl_protections()) == 1
    assert pool.gpu_lifecycle_records == []


def test_gpu_slot_reuse_increments_generation_and_records_capacity_release():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(protected_blocks=[], scope="disabled")
    block = pool.get_new_blocks(1)[0]
    first_generation = pool.allocation_generations[block.block_id]
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks([block])

    reused_block = pool.get_new_blocks(1)[0]

    assert reused_block.block_id == block.block_id
    assert first_generation == 1
    assert pool.allocation_generations[block.block_id] == 2
    releases = [
        record
        for record in pool.gpu_lifecycle_records
        if record.event == "physical_released"
    ]
    assert releases == []


def test_hash_rekey_and_invalidation_close_only_content_mappings():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=8,
        enable_kv_cache_events=True,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(
        protected_blocks=[0],
        request_id="rekey-owner",
        accounting=True,
    )
    block = pool.get_new_blocks(1)[0]
    generation = pool.allocation_generations[block.block_id]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.cache_partial_block(
        request=request,
        block=block,
        num_tokens=8,
        kv_cache_group_id=0,
        block_size=16,
    )

    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )

    records = pool.gpu_lifecycle_records
    maps = [record for record in records if record.action == "map"]
    unmaps = [record for record in records if record.action == "unmap"]
    assert len(maps) == 2
    assert len(unmaps) == 1
    assert unmaps[0].reason == "hash_rekey"
    assert unmaps[0].parent_event_id == maps[0].event_id
    assert maps[0].mapping_id != maps[1].mapping_id
    assert maps[1].parent_event_id == next(
        record.event_id for record in records if record.action == "allocate"
    )
    cancelled = next(
        record
        for record in records
        if record.action == "lease" and record.status == "cancelled"
    )
    retention_release = next(
        record
        for record in records
        if record.action == "release" and record.binding_kind == "workflow_retention"
    )
    assert records.index(cancelled) < records.index(retention_release)
    assert records.index(retention_release) < records.index(unmaps[0])
    assert records.index(unmaps[0]) < records.index(maps[1])
    assert pool.allocation_generations[block.block_id] == generation
    assert not any(
        record.event == "physical_released" for record in pool.gpu_lifecycle_records
    )

    before_invalidation = len(records)
    pool.evict_blocks({block.block_id})
    invalidation = pool.gpu_lifecycle_records[before_invalidation:]
    assert [
        (record.action, record.status)
        for record in invalidation
        if record.action in {"lease", "release", "unmap", "evict"}
    ] == [
        ("lease", "cancelled"),
        ("release", "completed"),
        ("unmap", "completed"),
    ]


def test_shared_hash_protections_are_scoped_by_slot_and_owner():
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
        enable_gpu_lifecycle_records=True,
    )
    block_a, block_b = pool.get_new_blocks(2)
    request_a = _request(
        protected_blocks=[0],
        request_id="owner-a",
        workflow_id="workflow-a",
        offload_trace_file="/tmp/owner-a.jsonl",
        offload_run_id="run-a",
        offload_phase="candidate",
    )
    request_b = _request(
        protected_blocks=[0], request_id="owner-b", workflow_id="workflow-b"
    )
    for request, block in ((request_a, block_a), (request_b, block_b)):
        pool.cache_full_blocks(
            request=request,
            blocks=[block],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=16,
            kv_cache_group_id=0,
        )

    protections = pool.get_ttl_protections()
    assert len(protections) == 2
    assert len({protection.physical_slot for protection in protections}) == 2
    assert len({protection.content_handle for protection in protections}) == 1
    owner_a = next(
        protection
        for protection in protections
        if protection.owner_snapshot.request_id == "owner-a"
    ).owner_snapshot
    assert owner_a.workflow_id == "workflow-a"
    assert owner_a.offload_trace_id == "trace-owner-a"
    assert owner_a.offload_trace_file == "/tmp/owner-a.jsonl"
    assert owner_a.offload_run_id == "run-a"
    assert owner_a.offload_phase == "candidate"

    pool.evict_blocks({block_a.block_id})

    protections = pool.get_ttl_protections()
    assert {protection.owner_snapshot.request_id for protection in protections} == {
        "owner-b"
    }
    invalidations = [
        record
        for record in pool.gpu_lifecycle_records
        if record.reason == "connector_invalidation"
    ]
    assert invalidations == []

    request_c = _request(protected_blocks=[0], request_id="owner-c")
    pool.refresh_ttl_protection(request_c, ([block_b],))

    assert {
        protection.owner_snapshot.request_id
        for protection in pool.get_ttl_protections()
    } == {"owner-b", "owner-c"}


def test_shared_hash_expiry_preserves_legacy_hash_counter(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    block_a, block_b = pool.get_new_blocks(2)
    for request_id, block in (("owner-a", block_a), ("owner-b", block_b)):
        pool.cache_full_blocks(
            request=_request(
                protected_blocks=[0],
                ttl_duration=10.0,
                request_id=request_id,
            ),
            blocks=[block],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=16,
            kv_cache_group_id=0,
        )

    clock[0] = 100.020
    snapshot = pool.get_ttl_retention_snapshot()

    assert snapshot["expired_protections"] == 2
    assert snapshot["expired_blocks"] == 1
    assert snapshot["active_protected_hashes"] == 0


def test_indefinite_owner_metadata_is_merged_without_audit():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    block = pool.get_new_blocks(1)[0]
    first_request = _request(protected_blocks=[0], request_id="owner-0")
    pool.cache_full_blocks(
        request=first_request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.free_blocks([block])

    for owner_index in range(1, 101):
        request = _request(
            protected_blocks=[0],
            request_id=f"owner-{owner_index}",
        )
        segment_id = f"owner-segment-{owner_index}"
        request.kv_transfer_params["kv_segments"][0]["segment_id"] = segment_id
        request.kv_transfer_params["kv_policy_intents"][0]["segment_id"] = segment_id
        pool.touch([block])
        pool.refresh_ttl_protection(request, ([block],))
        pool.free_blocks([block])

    protections = pool.get_ttl_protections()
    assert len(protections) == 1
    assert protections[0].owner_snapshot.request_id is None
    assert len(pool.ttl_protected_block_hashes) == 1


def test_forced_release_uses_one_decision_timestamp(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(
        protected_blocks=[0],
        ttl_duration=1.0,
        accounting=True,
    )
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.sync_request_bindings(request, ([],), reason="request_free")
    pool.free_blocks([block])

    clock[0] = 100.0009
    pool.get_new_blocks(1)

    release = next(
        record
        for record in pool.gpu_lifecycle_records
        if record.event == "physical_released"
    )
    assert release.reason == "forced_before_deadline"
    assert release.timestamp == 100.0009
    assert release.timestamp < release.protections[0].deadline
    assert pool.ttl_retention_stats["expired_protections"] == 0
    records = pool.gpu_lifecycle_records
    lease_terminal = next(
        record
        for record in records
        if record.action == "lease" and record.status == "cancelled"
    )
    retention_release = next(
        record
        for record in records
        if record.action == "release" and record.binding_kind == "workflow_retention"
    )
    unmap = next(record for record in records if record.action == "unmap")
    assert lease_terminal.reason == "forced_before_deadline"
    assert records.index(lease_terminal) < records.index(retention_release)
    assert records.index(retention_release) < records.index(unmap)
    assert records.index(unmap) < records.index(release)


def test_gpu_lifecycle_recording_requires_explicit_opt_in():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        enable_kv_cache_events=True,
    )
    request = _request(protected_blocks=[0], accounting=True)
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.sync_request_bindings(request, ([],), reason="request_free")
    pool.free_blocks([block])

    pool.get_new_blocks(1)

    assert pool.allocation_generations[block.block_id] == 2
    assert pool.ttl_retention_stats["forced_evict_blocks"] == 1
    assert pool._released_allocation_generations is None
    assert pool._slot_content_handles is None
    assert pool.gpu_lifecycle_records == []
    assert pool.take_gpu_lifecycle_records() == []


def test_gpu_lifecycle_recording_does_not_require_kv_events():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(protected_blocks=[0], accounting=True)
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.sync_request_bindings(request, ([],), reason="request_free")
    pool.free_blocks([block])
    pool.get_new_blocks(1)

    records = pool.take_gpu_lifecycle_records()
    assert any(record.event == "allocated" for record in records)
    assert any(record.event == "physical_released" for record in records)
    assert pool.take_gpu_lifecycle_records() == []


def test_workflow_terminal_detaches_all_indefinite_audit_owners():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    block = pool.get_new_blocks(1)[0]
    first = _request(
        protected_blocks=[0],
        request_id="owner-0",
        workflow_id="workflow-terminal",
    )
    pool.cache_full_blocks(
        request=first,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    for idx in range(1, 101):
        owner = _request(
            protected_blocks=[0],
            request_id=f"owner-{idx}",
            workflow_id="workflow-terminal",
        )
        pool.refresh_ttl_protection(owner, ([block],))

    assert len(pool.get_ttl_protections()) == 101
    terminal = _request(
        protected_blocks=[0],
        request_id="terminal",
        workflow_id="workflow-terminal",
    )
    terminal.kv_transfer_params["offload_workflow_terminal"] = True
    pool.refresh_ttl_protection(terminal, ([block],))
    pool.refresh_ttl_protection(terminal, ([block],))

    assert pool.get_ttl_protections() == ()
    terminal_records = [
        record
        for record in pool.gpu_lifecycle_records
        if record.event == "ttl_cancelled"
        and record.reason == "workflow_terminal_detach"
    ]
    assert terminal_records == []


def test_workflow_terminal_detaches_merged_non_audit_owner():
    pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    block = pool.get_new_blocks(1)[0]
    first = _request(
        protected_blocks=[0],
        request_id="owner-0",
        workflow_id="merged-workflow",
    )
    pool.cache_full_blocks(
        request=first,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    for idx in range(1, 101):
        owner = _request(
            protected_blocks=[0],
            request_id=f"owner-{idx}",
            workflow_id="merged-workflow",
        )
        pool.refresh_ttl_protection(owner, ([block],))

    (protection,) = pool.get_ttl_protections()
    assert protection.owner_snapshot.request_id is None
    assert protection.owner_snapshot.workflow_id == "merged-workflow"
    terminal = _request(
        protected_blocks=[0],
        request_id="terminal",
        workflow_id="merged-workflow",
    )
    terminal.kv_transfer_params["offload_workflow_terminal"] = True
    pool.refresh_ttl_protection(terminal, ([block],))

    assert pool.get_ttl_protections() == ()


def test_strict_ttl_refresh_cancels_old_lease_before_new_schedule(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("vllm.v1.core.block_pool.time.monotonic", lambda: clock[0])
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(
        protected_blocks=[0],
        ttl_duration=50.0,
        accounting=True,
    )
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )

    clock[0] = 100.020
    pool.refresh_ttl_protection(request, ([block],))

    lease_records = [
        record for record in pool.gpu_lifecycle_records if record.action == "lease"
    ]
    assert [record.status for record in lease_records] == [
        "scheduled",
        "cancelled",
        "scheduled",
    ]
    assert lease_records[1].reason == "ttl_refresh"
    assert lease_records[1].parent_event_id == lease_records[0].event_id
    assert lease_records[2].lease_id != lease_records[0].lease_id
    assert lease_records[2].registered_at == 100.020
    retention_binds = [
        record
        for record in pool.gpu_lifecycle_records
        if record.action == "bind" and record.binding_kind == "workflow_retention"
    ]
    retention_releases = [
        record
        for record in pool.gpu_lifecycle_records
        if record.action == "release" and record.binding_kind == "workflow_retention"
    ]
    assert len(retention_binds) == 1
    assert retention_releases == []


def test_workflow_terminal_barrier_closes_idle_generation_in_order():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(protected_blocks=[0], accounting=True)
    block = pool.get_new_blocks(1)[0]
    generation = pool.allocation_generations[block.block_id]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    request.kv_transfer_params["offload_workflow_terminal"] = True
    pool.refresh_ttl_protection(request, ([block],))
    pool.sync_request_bindings(request, ([],), reason="request_free")
    pool.free_blocks([block])

    pool.close_workflow_lifecycle(request)
    pool.close_workflow_lifecycle(request)

    records = pool.gpu_lifecycle_records
    lease_terminal = next(
        record
        for record in records
        if record.action == "lease" and record.status == "cancelled"
    )
    retention_release = next(
        record
        for record in records
        if record.action == "release" and record.binding_kind == "workflow_retention"
    )
    request_release = next(
        record
        for record in records
        if record.action == "release" and record.binding_kind == "request"
    )
    unmap = next(record for record in records if record.action == "unmap")
    evict = next(record for record in records if record.action == "evict")
    assert records.index(lease_terminal) < records.index(retention_release)
    assert records.index(retention_release) < records.index(request_release)
    assert records.index(request_release) < records.index(unmap)
    assert records.index(unmap) < records.index(evict)
    assert evict.reason == "workflow_terminal"
    assert (block.block_id, generation) not in pool._gpu_allocation_states
    assert pool._allocation_producer_bindings == {}
    assert pool._workflow_retention_bindings == {}


def test_reset_barrier_closes_generation_then_slot_reuse_increments_generation():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(protected_blocks=[], scope="disabled", accounting=True)
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    pool.cache_full_blocks(
        request=request,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    pool.sync_request_bindings(request, ([],), reason="request_free")
    pool.free_blocks([block])

    assert pool.reset_prefix_cache()
    unmap = next(
        record for record in pool.gpu_lifecycle_records if record.action == "unmap"
    )
    evict = next(
        record for record in pool.gpu_lifecycle_records if record.action == "evict"
    )
    assert unmap.reason == "prefix_cache_reset"
    assert evict.reason == "reset"
    assert pool._gpu_allocation_states == {}

    replacement = pool.get_new_blocks(1)[0]
    assert replacement is block
    assert pool.allocation_generations[block.block_id] == 2


def test_barrier_and_physical_release_fail_closed_on_residual_state():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=False,
        hash_block_size=16,
        enable_gpu_lifecycle_records=True,
    )
    request = _request(protected_blocks=[], scope="disabled", accounting=True)
    block = pool.get_new_blocks(1)[0]
    pool.sync_request_bindings(request, ([block],), reason="allocation")
    with pytest.raises(ValueError, match="live runtime references"):
        pool.close_workflow_lifecycle(request)

    pool.sync_request_bindings(request, ([],), reason="request_free")
    pool.free_blocks([block])
    pool._allocation_producer_bindings.pop((block.block_id, 1))
    with pytest.raises(ValueError, match="lost producer binding"):
        pool.get_new_blocks(1)
