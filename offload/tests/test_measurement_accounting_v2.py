import copy
import json

import pytest

from offload.benchmarks.measurement.accounting import audit_events, audit_jsonl


def _block(block_id, byte_count, generation=1):
    return {
        "block_id": block_id,
        "identity_kind": "physical_slot",
        "allocation_generation": generation,
        "byte_count": byte_count,
    }


def _event(
    event_id,
    action,
    status,
    operation_id,
    blocks,
    timestamp_ns,
    *,
    parent_event_id=None,
    run_id="run-1",
    phase="candidate",
    workflow_id="workflow-1",
    request_id="request-1",
    source="unit-test",
    source_tier="gpu",
    target_tier="cpu",
    observed_byte_count="auto",
    reason="unit-test",
    **extra,
):
    byte_count = sum(block["byte_count"] for block in blocks)
    if observed_byte_count == "auto":
        observed_byte_count = None if status == "scheduled" else byte_count
    return {
        "schema_version": "kv_lifecycle_event_v2",
        "event_id": event_id,
        "parent_event_id": parent_event_id,
        "run_id": run_id,
        "phase": phase,
        "source": source,
        "workflow_id": workflow_id,
        "request_id": request_id,
        "operation_id": operation_id,
        "action": action,
        "status": status,
        "reason": reason,
        "timestamp_ns": timestamp_ns,
        "source_tier": source_tier,
        "target_tier": target_tier,
        "blocks": copy.deepcopy(blocks),
        "block_count": len(blocks),
        "byte_count": byte_count,
        "observed_byte_count": observed_byte_count,
        **extra,
    }


def _closed_trace():
    cpu_payload = [_block("cpu:0", 1024)]
    cpu_capacity = [_block("cpu:0", 2048)]
    gpu_capacity = [_block("gpu:0", 4096)]
    gpu_binding = [_block("gpu:0", 0)]
    rows = [
        _event(
            "cpu-allocate",
            "allocate",
            "completed",
            "cpu-allocate-op",
            cpu_capacity,
            1,
            request_id="cpu-producer",
            source_tier="free",
            target_tier="cpu",
        )
    ]
    timestamp = 2
    for action in ("save", "load", "prefetch"):
        source_tier, target_tier = (
            ("gpu", "cpu") if action == "save" else ("cpu", "gpu")
        )
        rows.extend(
            [
                _event(
                    f"{action}-scheduled",
                    action,
                    "scheduled",
                    f"{action}-op",
                    cpu_payload,
                    timestamp,
                    source_tier=source_tier,
                    target_tier=target_tier,
                ),
                _event(
                    f"{action}-completed",
                    action,
                    "completed",
                    f"{action}-op",
                    cpu_payload,
                    timestamp + 1,
                    parent_event_id=f"{action}-scheduled",
                    source_tier=source_tier,
                    target_tier=target_tier,
                ),
            ]
        )
        timestamp += 2
    rows.extend(
        [
            _event(
                "gpu-allocate",
                "allocate",
                "completed",
                "gpu-allocate-op",
                gpu_capacity,
                8,
                source_tier="free",
                target_tier="gpu",
            ),
            _event(
                "bind",
                "bind",
                "completed",
                "bind-op",
                gpu_binding,
                10,
                parent_event_id="gpu-allocate",
                source_tier="gpu",
                target_tier="gpu",
                binding_id="binding-1",
                binding_kind="workflow_retention",
            ),
            _event(
                "map",
                "map",
                "completed",
                "map-op",
                gpu_binding,
                9,
                parent_event_id="gpu-allocate",
                source_tier="gpu",
                target_tier="gpu",
                mapping_id="mapping-1",
                content_handle="content-1",
            ),
            _event(
                "request-bind",
                "bind",
                "completed",
                "request-bind-op",
                gpu_binding,
                10,
                parent_event_id="gpu-allocate",
                source_tier="gpu",
                target_tier="gpu",
                binding_id="request-binding-1",
                binding_kind="request",
            ),
            _event(
                "lease-scheduled",
                "lease",
                "scheduled",
                "lease-op",
                gpu_binding,
                11,
                parent_event_id="bind",
                source_tier="gpu",
                target_tier="gpu",
                binding_kind="workflow_retention",
                binding_id="binding-1",
                lease_id="lease-1",
                registered_timestamp_ns=11,
                deadline_timestamp_ns=20,
            ),
            _event(
                "lease-completed",
                "lease",
                "completed",
                "lease-op",
                gpu_binding,
                20,
                parent_event_id="lease-scheduled",
                source_tier="gpu",
                target_tier="gpu",
                binding_id="binding-1",
                binding_kind="workflow_retention",
                lease_id="lease-1",
                observation_timestamp_ns=20,
                reason="deadline_expired",
            ),
            _event(
                "release",
                "release",
                "completed",
                "release-op",
                gpu_binding,
                21,
                parent_event_id="bind",
                source_tier="gpu",
                target_tier="free",
                binding_id="binding-1",
                binding_kind="workflow_retention",
            ),
            _event(
                "unmap",
                "unmap",
                "completed",
                "unmap-op",
                gpu_binding,
                23,
                parent_event_id="map",
                source_tier="gpu",
                target_tier="gpu",
                mapping_id="mapping-1",
                content_handle="content-1",
            ),
            _event(
                "request-release",
                "release",
                "completed",
                "request-release-op",
                gpu_binding,
                22,
                parent_event_id="request-bind",
                source_tier="gpu",
                target_tier="free",
                binding_id="request-binding-1",
                binding_kind="request",
            ),
            _event(
                "gpu-evict",
                "evict",
                "completed",
                "gpu-evict-op",
                gpu_capacity,
                24,
                parent_event_id="gpu-allocate",
                source_tier="gpu",
                target_tier="free",
            ),
            _event(
                "cpu-evict",
                "evict",
                "completed",
                "cpu-evict-op",
                cpu_capacity,
                25,
                parent_event_id="cpu-allocate",
                request_id="cpu-producer",
                source_tier="cpu",
                target_tier="free",
            ),
        ]
    )
    return rows


def _by_id(rows, event_id):
    return next(row for row in rows if row["event_id"] == event_id)


def test_v2_accounting_accepts_five_fully_closed_state_machines():
    report = audit_events(_closed_trace())

    assert report["gates"]["passed"] is True
    assert report["missing_actions"] == []
    assert report["physical_allocations"] == {
        "allocated": 2,
        "evicted": 2,
        "live": 0,
        "allocated_bytes": 6144,
        "evicted_bytes": 6144,
    }
    assert report["owner_bindings"] == {"opened": 2, "released": 2, "live": 0}
    assert report["content_mappings"] == {"opened": 1, "unmapped": 1, "live": 0}
    assert report["leases"] == {
        "opened": 1,
        "completed": 1,
        "failed": 0,
        "cancelled": 0,
        "live": 0,
    }
    assert report["payload_bytes"]["save"]["declared"] == 1024
    assert report["payload_bytes"]["save"]["observed"] == 1024


def test_v2_accounting_rejects_superseded_v1_rows():
    row = _closed_trace()[0]
    row["schema_version"] = "kv_lifecycle_event_v1"

    report = audit_events([row], required_actions=("allocate",))

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"]["unsupported_schema"] == 1


@pytest.mark.parametrize(
    ("field", "value", "issue"),
    [
        ("action", [], "unknown_action"),
        ("status", [], "invalid_atomic_status"),
        ("byte_count", "2048", "invalid_byte_count"),
    ],
)
def test_malformed_scalar_types_fail_closed_without_raising(field, value, issue):
    row = _closed_trace()[0]
    row[field] = value

    report = audit_events([row], required_actions=())

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"][issue] == 1


def test_non_mapping_event_fails_closed_without_raising():
    report = audit_events([None], required_actions=())

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"]["invalid_event_row"] == 1


def test_physical_evict_cannot_replace_owner_release():
    rows = [row for row in _closed_trace() if row["event_id"] != "release"]

    report = audit_events(rows)

    assert report["gates"]["physical_allocation_conservation"] is True
    assert report["gates"]["owner_binding_conservation"] is False
    assert report["issues"]["by_code"]["missing_binding_release"] == 1


def test_physical_evict_cannot_replace_content_unmap():
    rows = [row for row in _closed_trace() if row["event_id"] != "unmap"]

    report = audit_events(rows)

    assert report["gates"]["physical_allocation_conservation"] is True
    assert report["gates"]["content_mapping_conservation"] is False
    assert report["issues"]["by_code"]["missing_content_unmap"] == 1


def test_unmap_requires_immutable_content_identity():
    rows = _closed_trace()
    _by_id(rows, "unmap")["content_handle"] = "other-content"

    report = audit_events(rows)

    assert report["gates"]["content_mapping_conservation"] is False
    assert report["issues"]["by_code"]["content_mapping_identity_mismatch"] == 1


def test_transfer_pairing_is_scoped_by_workflow():
    rows = _closed_trace()
    _by_id(rows, "save-completed")["workflow_id"] = "workflow-2"

    report = audit_events(rows)

    assert report["gates"]["transfer_terminal_conservation"] is False
    assert report["issues"]["by_code"]["transfer_scheduled_cardinality"] == 1
    assert report["issues"]["by_code"]["transfer_terminal_cardinality"] == 1


def test_completed_atomic_event_requires_exact_observed_bytes():
    rows = _closed_trace()
    _by_id(rows, "cpu-evict")["observed_byte_count"] = 0

    report = audit_events(rows)

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"]["lifecycle_observed_byte_mismatch"] == 1


def test_duplicate_save_to_one_physical_allocation_is_rejected():
    rows = _closed_trace()
    scheduled = copy.deepcopy(_by_id(rows, "save-scheduled"))
    terminal = copy.deepcopy(_by_id(rows, "save-completed"))
    scheduled.update(
        event_id="save-2-scheduled",
        operation_id="save-2-op",
        workflow_id="workflow-2",
        request_id="request-2",
    )
    terminal.update(
        event_id="save-2-completed",
        parent_event_id="save-2-scheduled",
        operation_id="save-2-op",
        workflow_id="workflow-2",
        request_id="request-2",
    )
    rows[1:1] = [scheduled, terminal]

    report = audit_events(rows)

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"]["duplicate_save_allocation"] == 1


def test_payload_and_allocated_capacity_are_audited_separately():
    rows = _closed_trace()
    for event_id in ("save-scheduled", "save-completed"):
        row = _by_id(rows, event_id)
        row["blocks"][0]["byte_count"] = 3072
        row["byte_count"] = 3072
        if row["status"] == "completed":
            row["observed_byte_count"] = 3072

    report = audit_events(rows)

    assert report["physical_allocations"]["allocated_bytes"] == 6144
    assert report["payload_bytes"]["save"]["declared"] == 3072
    assert report["issues"]["by_code"]["transfer_payload_exceeds_allocation"] == 1


def test_allocation_identity_excludes_owner_and_includes_phase():
    rows = _closed_trace()
    duplicate = copy.deepcopy(_by_id(rows, "cpu-allocate"))
    duplicate.update(
        event_id="cpu-allocate-other-owner",
        operation_id="cpu-allocate-other-owner-op",
        workflow_id="workflow-2",
        request_id="request-2",
    )
    rows.append(duplicate)

    report = audit_events(rows)

    assert report["issues"]["by_code"]["duplicate_physical_allocation"] == 1

    duplicate["phase"] = "control"
    report = audit_events(rows[:-1] + [duplicate])
    assert "duplicate_physical_allocation" not in report["issues"]["by_code"]


@pytest.mark.parametrize(
    ("field", "value", "issue"),
    [
        ("parent_event_id", "gpu-allocate", "physical_evict_parent_mismatch"),
        ("request_id", "other-producer", "physical_allocation_lineage_mismatch"),
    ],
)
def test_physical_evict_requires_exact_parent_and_producer_lineage(field, value, issue):
    rows = _closed_trace()
    _by_id(rows, "cpu-evict")[field] = value

    report = audit_events(rows)

    assert report["gates"]["physical_allocation_conservation"] is False
    assert report["issues"]["by_code"][issue] == 1


def test_binding_requires_identity_and_exact_allocation_parent():
    rows = _closed_trace()
    del _by_id(rows, "bind")["binding_id"]

    report = audit_events(rows)

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"]["invalid_binding_id"] == 1


def test_binding_kind_is_required_and_lease_requires_retention_binding():
    rows = _closed_trace()
    _by_id(rows, "bind")["binding_kind"] = "request"
    _by_id(rows, "release")["binding_kind"] = "request"

    report = audit_events(rows)

    assert report["gates"]["lease_terminal_conservation"] is False
    assert report["issues"]["by_code"]["lease_requires_retention_binding"] == 1

    del _by_id(rows, "bind")["binding_kind"]
    report = audit_events(rows)
    assert report["issues"]["by_code"]["invalid_binding_kind"] == 1


@pytest.mark.parametrize(
    ("event_id", "field", "value", "issue"),
    [
        (
            "lease-scheduled",
            "binding_kind",
            None,
            "invalid_lease_binding_kind",
        ),
        (
            "lease-scheduled",
            "timestamp_ns",
            12,
            "lease_registration_timestamp_mismatch",
        ),
        (
            "lease-scheduled",
            "observation_timestamp_ns",
            11,
            "unexpected_lease_observation_timestamp",
        ),
        (
            "lease-completed",
            "registered_timestamp_ns",
            11,
            "unexpected_lease_registration_timestamps",
        ),
        (
            "save-scheduled",
            "parent_event_id",
            "cpu-allocate",
            "unexpected_action_parent",
        ),
        (
            "cpu-allocate",
            "binding_id",
            "unexpected",
            "unexpected_action_metadata",
        ),
        ("save-completed", "target_tier", "gpu", "transfer_tier_mismatch"),
    ],
)
def test_v2_action_specific_semantics_fail_closed(event_id, field, value, issue):
    rows = _closed_trace()
    _by_id(rows, event_id)[field] = value

    report = audit_events(rows)

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"][issue] == 1


def test_duplicate_binding_release_is_rejected():
    rows = _closed_trace()
    duplicate = copy.deepcopy(_by_id(rows, "release"))
    duplicate.update(event_id="release-duplicate", operation_id="release-duplicate-op")
    rows.append(duplicate)

    report = audit_events(rows)

    assert report["gates"]["owner_binding_conservation"] is False
    assert report["issues"]["by_code"]["duplicate_binding_release"] == 1


def test_lease_completed_requires_deadline_and_observation_time():
    rows = _closed_trace()
    terminal = _by_id(rows, "lease-completed")
    terminal["timestamp_ns"] = 19
    terminal["observation_timestamp_ns"] = 19

    report = audit_events(rows)

    assert report["gates"]["lease_terminal_conservation"] is False
    assert report["issues"]["by_code"]["lease_completed_before_deadline"] == 1


def test_lease_requires_exactly_one_terminal():
    missing = [row for row in _closed_trace() if row["event_id"] != "lease-completed"]
    report = audit_events(missing)
    assert report["issues"]["by_code"]["lease_terminal_cardinality"] == 1

    duplicate = _closed_trace()
    terminal = copy.deepcopy(_by_id(duplicate, "lease-completed"))
    terminal["event_id"] = "lease-completed-duplicate"
    duplicate.append(terminal)
    report = audit_events(duplicate)
    assert report["issues"]["by_code"]["lease_terminal_cardinality"] == 1


def test_release_must_follow_lease_terminal():
    rows = _closed_trace()
    _by_id(rows, "release")["timestamp_ns"] = 19

    report = audit_events(rows)

    assert report["gates"]["owner_binding_conservation"] is True
    assert report["gates"]["lifecycle_ordering"] is False
    assert report["issues"]["by_code"]["binding_released_before_lease_terminal"] == 1


def test_content_unmap_must_follow_all_binding_releases():
    rows = _closed_trace()
    _by_id(rows, "unmap")["timestamp_ns"] = 19

    report = audit_events(rows)

    assert report["gates"]["content_mapping_conservation"] is True
    assert report["gates"]["owner_binding_conservation"] is True
    assert report["gates"]["lifecycle_ordering"] is False
    assert report["issues"]["by_code"]["content_unmapped_before_binding_release"] == 1


def test_request_binding_can_release_while_retention_lease_is_live():
    rows = _closed_trace()
    _by_id(rows, "request-release")["timestamp_ns"] = 12

    report = audit_events(rows)

    assert report["gates"]["passed"] is True
    assert report["issues"]["total"] == 0


def test_failed_transfer_accepts_exact_partial_observation():
    rows = _closed_trace()
    terminal = _by_id(rows, "save-completed")
    terminal["status"] = "failed"
    terminal["observed_byte_count"] = 512

    report = audit_events(rows)

    assert report["gates"]["passed"] is True
    assert report["transfer_balance"]["save"]["failed_operations"] == 1
    assert report["payload_bytes"]["save"]["observed"] == 512


@pytest.mark.parametrize(
    ("status", "observed", "issue"),
    [
        ("cancelled", None, "missing_observed_byte_count"),
        ("failed", 2048, "observed_byte_count_exceeds_declared"),
    ],
)
def test_bounded_transfer_terminal_requires_exact_observation(status, observed, issue):
    rows = _closed_trace()
    terminal = _by_id(rows, "save-completed")
    terminal["status"] = status
    terminal["observed_byte_count"] = observed

    report = audit_events(rows)

    assert report["gates"]["passed"] is False
    assert report["issues"]["by_code"][issue] == 1


def test_jsonl_audit_uses_v2_rows_as_the_canonical_ledger(tmp_path):
    rows = [
        {"schema_version": "kv_lifecycle_event_v1", "event_id": "old"},
        *_closed_trace(),
    ]
    trace = tmp_path / "mixed.jsonl"
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    report = audit_jsonl(trace)

    assert report["gates"]["passed"] is True
    assert report["rows"] == len(rows) - 1
    assert report["source_rows"] == len(rows)
    assert report["canonical_rows"] == len(rows) - 1
    assert report["ignored_noncanonical_rows"] == 1


def test_runtime_writer_and_auditor_share_v2_contract(tmp_path):
    from vllm.v1.kv_offload.lifecycle import (
        LifecycleBlockRef,
        LifecycleIdentity,
        append_lifecycle_event,
    )

    trace = tmp_path / "runtime-writer.jsonl"
    metadata_fields = (
        "binding_kind",
        "binding_id",
        "mapping_id",
        "content_handle",
        "lease_id",
        "registered_timestamp_ns",
        "deadline_timestamp_ns",
        "observation_timestamp_ns",
    )
    for row in _closed_trace():
        identity = LifecycleIdentity(
            trace_file=str(trace),
            trace_id="trace-1",
            run_id=row["run_id"],
            phase=row["phase"],
            workflow_id=row["workflow_id"],
            request_id=row["request_id"],
        )
        metadata = {field: row[field] for field in metadata_fields if field in row}
        blocks = tuple(
            LifecycleBlockRef(
                block_id=block["block_id"],
                identity_kind=block["identity_kind"],
                allocation_generation=block["allocation_generation"],
                byte_count=block["byte_count"],
            )
            for block in row["blocks"]
        )
        append_lifecycle_event(
            identity,
            source=row["source"],
            action=row["action"],
            status=row["status"],
            operation_id=row["operation_id"],
            reason=row["reason"],
            source_tier=row["source_tier"],
            target_tier=row["target_tier"],
            blocks=blocks,
            parent_event_id=row["parent_event_id"],
            observed_byte_count=row["observed_byte_count"],
            timestamp_ns=row["timestamp_ns"],
            event_id=row["event_id"],
            **metadata,
        )

    report = audit_jsonl(trace)

    assert report["gates"]["passed"] is True
    assert report["issues"]["total"] == 0
    assert report["canonical_rows"] == len(_closed_trace())
