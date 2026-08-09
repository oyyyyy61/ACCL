# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from typing import Any

import pytest

from vllm.v1.kv_offload.lifecycle import (
    LIFECYCLE_EVENT_SCHEMA,
    LifecycleBlockRef,
    append_lifecycle_event,
    lifecycle_identity_from_params,
)


def _params(trace_file):
    return {
        "offload_lifecycle_accounting": True,
        "offload_trace_file": str(trace_file),
        "offload_trace_id": "trace-1",
        "offload_run_id": "run-1",
        "offload_phase": "candidate",
        "offload_workflow_id": "workflow-1",
    }


def _identity(tmp_path):
    identity = lifecycle_identity_from_params(
        "req-1", _params(tmp_path / "trace.jsonl")
    )
    assert identity is not None
    return identity


def _physical_block(byte_count: int = 4096) -> LifecycleBlockRef:
    return LifecycleBlockRef(
        block_id="gpu:7",
        identity_kind="physical_slot",
        allocation_generation=3,
        byte_count=byte_count,
    )


def _append(
    identity,
    *,
    action="allocate",
    status="completed",
    blocks=None,
    parent_event_id=None,
    observed_byte_count: int | None = None,
    timestamp_ns=10,
    **kwargs: Any,
):
    if blocks is None:
        blocks = (_physical_block(),)
    if observed_byte_count is None and status != "scheduled":
        observed_byte_count = sum(block.byte_count for block in blocks)
    return append_lifecycle_event(
        identity,
        source="test",
        action=action,
        status=status,
        operation_id=f"{action}-operation",
        reason="unit_test",
        source_tier="free" if action == "allocate" else "gpu",
        target_tier="gpu" if action != "evict" else "free",
        blocks=blocks,
        parent_event_id=parent_event_id,
        observed_byte_count=observed_byte_count,
        timestamp_ns=timestamp_ns,
        **kwargs,
    )


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_lifecycle_identity_is_explicitly_enabled(tmp_path):
    assert lifecycle_identity_from_params("req-1", None) is None
    assert (
        lifecycle_identity_from_params(
            "req-1", {"offload_trace_file": str(tmp_path / "trace.jsonl")}
        )
        is None
    )


@pytest.mark.parametrize(
    "missing_field",
    [
        "offload_trace_file",
        "offload_trace_id",
        "offload_run_id",
        "offload_phase",
        "offload_workflow_id",
    ],
)
def test_lifecycle_identity_rejects_missing_fields(tmp_path, missing_field):
    params = _params(tmp_path / "trace.jsonl")
    del params[missing_field]

    with pytest.raises(ValueError, match=missing_field):
        lifecycle_identity_from_params("req-1", params)


def test_lifecycle_writer_emits_canonical_v2_transfer_pair(tmp_path):
    trace_file = tmp_path / "nested" / "trace.jsonl"
    identity = lifecycle_identity_from_params("req-1", _params(trace_file))
    assert identity is not None
    blocks = (_physical_block(),)

    scheduled_id = _append(
        identity,
        action="save",
        status="scheduled",
        blocks=blocks,
        observed_byte_count=None,
    )
    _append(
        identity,
        action="save",
        status="completed",
        blocks=blocks,
        parent_event_id=scheduled_id,
    )

    rows = _rows(trace_file)
    assert [row["status"] for row in rows] == ["scheduled", "completed"]
    assert all(row["schema_version"] == LIFECYCLE_EVENT_SCHEMA for row in rows)
    assert LIFECYCLE_EVENT_SCHEMA == "kv_lifecycle_event_v2"
    assert rows[1]["parent_event_id"] == rows[0]["event_id"]
    assert rows[0]["blocks"] == rows[1]["blocks"]
    assert rows[1]["observed_byte_count"] == rows[1]["byte_count"] == 4096
    assert rows[0]["binding_id"] is None
    assert rows[0]["mapping_id"] is None
    assert rows[0]["lease_id"] is None


@pytest.mark.parametrize(
    ("action", "parent", "metadata"),
    [
        ("allocate", None, {}),
        ("evict", "allocate-event", {}),
        (
            "map",
            "allocate-event",
            {"mapping_id": "map-1", "content_handle": "sha256:abc"},
        ),
        (
            "unmap",
            "map-event",
            {"mapping_id": "map-1", "content_handle": "sha256:abc"},
        ),
    ],
)
def test_physical_and_mapping_actions_emit_one_physical_ref(
    tmp_path, action, parent, metadata
):
    identity = _identity(tmp_path)
    blocks = (_physical_block(0),) if action in {"map", "unmap"} else None

    _append(
        identity,
        action=action,
        blocks=blocks,
        parent_event_id=parent,
        event_id=f"{action}-event",
        **metadata,
    )

    row = _rows(tmp_path / "trace.jsonl")[0]
    assert row["action"] == action
    assert row["block_count"] == 1
    expected_bytes = 0 if action in {"map", "unmap"} else 4096
    assert row["byte_count"] == row["observed_byte_count"] == expected_bytes
    assert row["blocks"][0]["identity_kind"] == "physical_slot"


@pytest.mark.parametrize("action", ["bind", "release"])
@pytest.mark.parametrize("binding_kind", ["request", "workflow_retention"])
def test_binding_actions_emit_one_zero_byte_ref(tmp_path, action, binding_kind):
    identity = _identity(tmp_path)

    _append(
        identity,
        action=action,
        blocks=(_physical_block(0),),
        parent_event_id="parent-event",
        binding_kind=binding_kind,
        binding_id="binding-1",
    )

    row = _rows(tmp_path / "trace.jsonl")[0]
    assert row["binding_kind"] == binding_kind
    assert row["binding_id"] == "binding-1"
    assert row["block_count"] == 1
    assert row["byte_count"] == row["observed_byte_count"] == 0


def test_lease_pair_carries_strict_identity_and_timestamps(tmp_path):
    trace_file = tmp_path / "trace.jsonl"
    identity = _identity(tmp_path)
    blocks = (_physical_block(0),)

    scheduled_id = _append(
        identity,
        action="lease",
        status="scheduled",
        blocks=blocks,
        parent_event_id="retention-bind-event",
        observed_byte_count=None,
        timestamp_ns=100,
        binding_kind="workflow_retention",
        binding_id="retention-binding-1",
        lease_id="lease-1",
        registered_timestamp_ns=100,
        deadline_timestamp_ns=200,
    )
    _append(
        identity,
        action="lease",
        status="completed",
        blocks=blocks,
        parent_event_id=scheduled_id,
        timestamp_ns=220,
        binding_kind="workflow_retention",
        binding_id="retention-binding-1",
        lease_id="lease-1",
        observation_timestamp_ns=220,
    )

    scheduled, terminal = _rows(trace_file)
    assert scheduled["registered_timestamp_ns"] == 100
    assert scheduled["deadline_timestamp_ns"] == 200
    assert scheduled["observation_timestamp_ns"] is None
    assert terminal["registered_timestamp_ns"] is None
    assert terminal["deadline_timestamp_ns"] is None
    assert terminal["observation_timestamp_ns"] == terminal["timestamp_ns"] == 220
    assert terminal["observed_byte_count"] == 0


@pytest.mark.parametrize("action", ["save", "load", "prefetch"])
@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_transfer_failed_and_cancelled_accept_exact_partial_bytes(
    tmp_path, action, status
):
    identity = _identity(tmp_path)

    _append(
        identity,
        action=action,
        status=status,
        parent_event_id="scheduled-event",
        observed_byte_count=1024,
    )

    row = _rows(tmp_path / "trace.jsonl")[0]
    assert row["status"] == status
    assert row["observed_byte_count"] == 1024


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_lease_failed_and_cancelled_accept_exact_zero_bytes(tmp_path, status):
    identity = _identity(tmp_path)

    _append(
        identity,
        action="lease",
        status=status,
        blocks=(_physical_block(0),),
        parent_event_id="lease-scheduled-event",
        timestamp_ns=150,
        binding_kind="workflow_retention",
        binding_id="retention-binding-1",
        lease_id="lease-1",
        observation_timestamp_ns=150,
    )

    row = _rows(tmp_path / "trace.jsonl")[0]
    assert row["observed_byte_count"] == 0


@pytest.mark.parametrize(
    ("action", "status", "parent", "match"),
    [
        ("allocate", "scheduled", None, "atomic actions"),
        ("allocate", "completed", "unexpected", "allocate cannot"),
        ("evict", "completed", None, "evict requires"),
        ("map", "completed", None, "map requires"),
        ("unmap", "completed", None, "unmap requires"),
        ("bind", "completed", None, "bind requires"),
        ("release", "completed", None, "release requires"),
        ("save", "scheduled", "unexpected", "scheduled transfer"),
        ("load", "failed", None, "sequenced terminal"),
        ("lease", "scheduled", None, "scheduled lease"),
        ("lease", "completed", None, "sequenced terminal"),
    ],
)
def test_action_status_and_parent_rules_fail_closed(
    tmp_path, action, status, parent, match
):
    identity = _identity(tmp_path)
    kwargs: dict[str, Any] = {}
    blocks = (_physical_block(),)
    observed = None if status == "scheduled" else 4096
    if action in {"map", "unmap"}:
        kwargs.update(mapping_id="map-1", content_handle="sha256:abc")
    elif action in {"bind", "release"}:
        blocks = (_physical_block(0),)
        observed = 0
        kwargs.update(binding_kind="request", binding_id="binding-1")
    elif action == "lease":
        blocks = (_physical_block(0),)
        observed = None if status == "scheduled" else 0
        kwargs.update(
            binding_kind="workflow_retention",
            binding_id="binding-1",
            lease_id="lease-1",
        )
        if status == "scheduled":
            kwargs.update(registered_timestamp_ns=10, deadline_timestamp_ns=20)
        else:
            kwargs.update(observation_timestamp_ns=10)

    with pytest.raises(ValueError, match=match):
        _append(
            identity,
            action=action,
            status=status,
            blocks=blocks,
            parent_event_id=parent,
            observed_byte_count=observed,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("action", "blocks", "metadata", "match"),
    [
        ("allocate", (), {}, "at least one"),
        (
            "allocate",
            (_physical_block(), _physical_block()),
            {},
            "duplicate allocation",
        ),
        ("allocate", (_physical_block(0),), {}, "positive allocation"),
        (
            "map",
            (_physical_block(),),
            {"mapping_id": "map-1", "content_handle": "sha256:abc"},
            "zero-byte",
        ),
        (
            "bind",
            (_physical_block(),),
            {"binding_kind": "request", "binding_id": "binding-1"},
            "zero-byte",
        ),
        ("save", (_physical_block(0),), {}, "positive transfer"),
    ],
)
def test_action_resource_shape_fails_closed(tmp_path, action, blocks, metadata, match):
    identity = _identity(tmp_path)
    parent = None if action == "allocate" else "parent-event"

    with pytest.raises(ValueError, match=match):
        _append(
            identity,
            action=action,
            blocks=blocks,
            parent_event_id=parent,
            observed_byte_count=sum(block.byte_count for block in blocks),
            **metadata,
        )


def test_canonical_actions_reject_content_address_refs(tmp_path):
    identity = _identity(tmp_path)
    content_ref = LifecycleBlockRef(
        block_id="sha256:abc",
        identity_kind="content_address",
        allocation_generation=0,
        byte_count=4096,
    )

    with pytest.raises(ValueError, match="physical_slot"):
        _append(identity, blocks=(content_ref,))


@pytest.mark.parametrize(
    ("action", "metadata", "match"),
    [
        ("map", {"content_handle": "sha256:abc"}, "mapping_id"),
        ("map", {"mapping_id": "map-1"}, "content_handle"),
        ("bind", {"binding_kind": "request"}, "binding_id"),
        ("bind", {"binding_kind": "invalid", "binding_id": "b"}, "binding_kind"),
        (
            "lease",
            {"binding_kind": "request", "binding_id": "b", "lease_id": "l"},
            "workflow_retention",
        ),
        ("allocate", {"binding_id": "unexpected"}, "cannot carry"),
    ],
)
def test_action_specific_metadata_is_required(tmp_path, action, metadata, match):
    identity = _identity(tmp_path)
    blocks = (
        (_physical_block(0),)
        if action in {"bind", "release", "lease"}
        else (_physical_block(),)
    )
    parent = None if action == "allocate" else "parent-event"

    with pytest.raises(ValueError, match=match):
        _append(
            identity,
            action=action,
            status="completed",
            blocks=blocks,
            parent_event_id=parent,
            **metadata,
        )


@pytest.mark.parametrize(
    ("registered", "deadline", "observation", "timestamp", "match"),
    [
        (None, 20, None, 10, "registered_timestamp_ns"),
        (10, None, None, 10, "deadline_timestamp_ns"),
        (20, 10, None, 20, "must not precede"),
        (10, 20, 15, 10, "cannot carry observation"),
        (10, 20, None, 11, "must equal registered"),
    ],
)
def test_scheduled_lease_timestamp_rules(
    tmp_path, registered, deadline, observation, timestamp, match
):
    identity = _identity(tmp_path)

    with pytest.raises(ValueError, match=match):
        _append(
            identity,
            action="lease",
            status="scheduled",
            blocks=(_physical_block(0),),
            parent_event_id="retention-bind-event",
            observed_byte_count=None,
            timestamp_ns=timestamp,
            binding_kind="workflow_retention",
            binding_id="binding-1",
            lease_id="lease-1",
            registered_timestamp_ns=registered,
            deadline_timestamp_ns=deadline,
            observation_timestamp_ns=observation,
        )


def test_lease_terminal_requires_matching_observation_timestamp(tmp_path):
    identity = _identity(tmp_path)
    common = {
        "action": "lease",
        "status": "cancelled",
        "blocks": (_physical_block(0),),
        "parent_event_id": "lease-scheduled-event",
        "binding_kind": "workflow_retention",
        "binding_id": "binding-1",
        "lease_id": "lease-1",
    }

    with pytest.raises(ValueError, match="observation_timestamp_ns"):
        _append(identity, timestamp_ns=30, **common)
    with pytest.raises(ValueError, match="must equal observation"):
        _append(identity, timestamp_ns=30, observation_timestamp_ns=31, **common)
    with pytest.raises(ValueError, match="cannot replace scheduled"):
        _append(
            identity,
            timestamp_ns=30,
            observation_timestamp_ns=30,
            registered_timestamp_ns=10,
            **common,
        )


@pytest.mark.parametrize(
    ("action", "status", "observed", "match"),
    [
        ("allocate", "completed", 0, "observed bytes equal"),
        ("save", "completed", 2048, "observed bytes equal"),
        ("save", "failed", 8192, "within declared"),
        ("prefetch", "cancelled", 8192, "within declared"),
        ("save", "scheduled", 0, "cannot carry observed"),
    ],
)
def test_observed_byte_rules_fail_closed(tmp_path, action, status, observed, match):
    identity = _identity(tmp_path)
    parent = None if action == "allocate" or status == "scheduled" else "scheduled"

    with pytest.raises(ValueError, match=match):
        _append(
            identity,
            action=action,
            status=status,
            parent_event_id=parent,
            observed_byte_count=observed,
        )


def test_terminal_requires_observed_bytes(tmp_path):
    identity = _identity(tmp_path)

    with pytest.raises(ValueError, match="require observed"):
        append_lifecycle_event(
            identity,
            source="test",
            action="load",
            status="failed",
            operation_id="load-operation",
            reason="worker_failure",
            source_tier="cpu",
            target_tier="gpu",
            blocks=(_physical_block(),),
            parent_event_id="load-scheduled",
        )


def test_extra_cannot_replace_common_or_action_specific_fields(tmp_path):
    identity = _identity(tmp_path)

    with pytest.raises(ValueError, match="canonical fields: event_id"):
        _append(identity, extra={"event_id": "replacement"})
    with pytest.raises(ValueError, match="canonical fields: mapping_id"):
        _append(
            identity,
            action="map",
            blocks=(_physical_block(0),),
            parent_event_id="allocate-event",
            mapping_id="map-1",
            content_handle="sha256:abc",
            extra={"mapping_id": "replacement"},
        )


def test_physical_block_ref_requires_valid_identity_and_generation():
    with pytest.raises(ValueError, match="positive"):
        LifecycleBlockRef(
            block_id="cpu:7",
            identity_kind="physical_slot",
            allocation_generation=0,
            byte_count=4096,
        )
    with pytest.raises(ValueError, match="integer"):
        LifecycleBlockRef(
            block_id="cpu:7",
            identity_kind="physical_slot",
            allocation_generation=True,
            byte_count=4096,
        )
    with pytest.raises(ValueError, match="non-empty string"):
        LifecycleBlockRef(
            block_id=7,  # type: ignore[arg-type]
            identity_kind="physical_slot",
            allocation_generation=1,
            byte_count=4096,
        )
