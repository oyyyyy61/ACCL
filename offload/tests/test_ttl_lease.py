from offload.core.identity import CacheBlockKey
from offload.core.ttl_lease import LeaseReason, TTLLease, TTLLeaseTable


def key(name):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def lease(lease_id, owner, binding_id, blocks, deadline):
    return TTLLease(
        lease_id=lease_id,
        owner_request_id=owner,
        binding_id=binding_id,
        covered_cache_block_keys=blocks,
        workflow_id="workflow",
        workflow_epoch=1,
        turn_id=1,
        start_time_mono=1.0,
        deadline_mono=deadline,
        reason=LeaseReason.TOOL_WAIT,
    )


def test_effective_deadline_uses_max_valid_lease_for_block():
    block = key("h1")
    table = TTLLeaseTable()
    table.add(lease("lease-a", "req-a", "bind-a", [block], 10.0))
    table.add(lease("lease-b", "req-b", "bind-b", [block], 20.0))

    assert table.has_active_lease(block)
    assert table.effective_deadline(block) == 20.0


def test_closing_predecessor_request_does_not_close_other_request_leases():
    block = key("h1")
    table = TTLLeaseTable()
    table.add(lease("lease-a", "req-a", "bind-a", [block], 10.0))
    table.add(lease("lease-b", "req-b", "bind-b", [block], 20.0))

    closed = table.close_owner_request("req-a", now_mono=5.0)

    assert [item.lease_id for item in closed] == ["lease-a"]
    assert not closed[0].valid
    assert table.has_active_lease(block)
    assert table.effective_deadline(block) == 20.0


def test_lease_scope_is_cache_block_not_semantic_segment():
    first = key("same-semantic-physical-a")
    second = key("same-semantic-physical-b")
    table = TTLLeaseTable()
    table.add(lease("lease-a", "req-a", "bind-a", [first], 10.0))

    assert table.has_active_lease(first)
    assert not table.has_active_lease(second)
    assert table.effective_deadline(second) is None
