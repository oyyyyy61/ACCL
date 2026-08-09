# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import fcntl
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

LIFECYCLE_EVENT_SCHEMA = "kv_lifecycle_event_v2"

LifecycleAction = Literal[
    "allocate",
    "evict",
    "map",
    "unmap",
    "bind",
    "release",
    "lease",
    "save",
    "load",
    "prefetch",
]
LifecycleStatus = Literal[
    "scheduled",
    "completed",
    "failed",
    "cancelled",
]
IdentityKind = Literal["content_address", "physical_slot"]
BindingKind = Literal["request", "workflow_retention"]

_TRANSFER_ACTIONS = frozenset({"save", "load", "prefetch"})
_PHYSICAL_ACTIONS = frozenset({"allocate", "evict"})
_MAPPING_ACTIONS = frozenset({"map", "unmap"})
_BINDING_ACTIONS = frozenset({"bind", "release"})
_LEASE_ACTIONS = frozenset({"lease"})
_ATOMIC_ACTIONS = _PHYSICAL_ACTIONS | _MAPPING_ACTIONS | _BINDING_ACTIONS
_SEQUENCED_ACTIONS = _TRANSFER_ACTIONS | _LEASE_ACTIONS
_SEQUENCED_STATUSES = frozenset({"scheduled", "completed", "failed", "cancelled"})
_BINDING_KINDS = frozenset({"request", "workflow_retention"})
_IDENTITY_PARAM_KEYS = {
    "trace_file": "offload_trace_file",
    "trace_id": "offload_trace_id",
    "run_id": "offload_run_id",
    "phase": "offload_phase",
    "workflow_id": "offload_workflow_id",
}


@dataclass(frozen=True, slots=True)
class LifecycleIdentity:
    """Fully specified identity for one strict lifecycle trace."""

    trace_file: str
    trace_id: str
    run_id: str
    phase: str
    workflow_id: str
    request_id: str

    def __post_init__(self) -> None:
        for name in (
            "trace_file",
            "trace_id",
            "run_id",
            "phase",
            "workflow_id",
            "request_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class LifecycleBlockRef:
    """One auditable content or physical allocation reference."""

    block_id: str
    identity_kind: IdentityKind
    allocation_generation: int
    byte_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id:
            raise ValueError("block_id must be a non-empty string")
        if self.identity_kind not in {"content_address", "physical_slot"}:
            raise ValueError(f"unsupported identity_kind: {self.identity_kind}")
        if type(self.allocation_generation) is not int:
            raise ValueError("allocation_generation must be an integer")
        if self.allocation_generation < 0:
            raise ValueError("allocation_generation must be non-negative")
        if self.identity_kind == "physical_slot" and self.allocation_generation == 0:
            raise ValueError("physical allocation_generation must be positive")
        if type(self.byte_count) is not int:
            raise ValueError("byte_count must be an integer")
        if self.byte_count < 0:
            raise ValueError("byte_count must be non-negative")


def lifecycle_identity_from_params(
    request_id: str,
    params: Mapping[str, Any] | None,
) -> LifecycleIdentity | None:
    """Build a strict identity when request-level accounting is enabled.

    The opt-in deliberately requires every identity field. Paper-facing runs
    must fail at the producer instead of repairing identifiers offline.
    """

    if not params or params.get("offload_lifecycle_accounting") is not True:
        return None
    if not request_id:
        raise ValueError("request_id must be non-empty")

    values: dict[str, str] = {}
    for field, key in _IDENTITY_PARAM_KEYS.items():
        value = params.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"offload lifecycle accounting requires non-empty {key}")
        values[field] = value
    return LifecycleIdentity(request_id=request_id, **values)


def append_lifecycle_event(
    identity: LifecycleIdentity,
    *,
    source: str,
    action: LifecycleAction,
    status: LifecycleStatus,
    operation_id: str,
    reason: str,
    source_tier: str,
    target_tier: str,
    blocks: Sequence[LifecycleBlockRef],
    parent_event_id: str | None = None,
    observed_byte_count: int | None = None,
    timestamp_ns: int | None = None,
    event_id: str | None = None,
    binding_kind: BindingKind | None = None,
    binding_id: str | None = None,
    mapping_id: str | None = None,
    content_handle: str | None = None,
    lease_id: str | None = None,
    registered_timestamp_ns: int | None = None,
    deadline_timestamp_ns: int | None = None,
    observation_timestamp_ns: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Validate and append one canonical lifecycle event."""

    try:
        block_refs = tuple(blocks)
    except TypeError as exc:
        raise ValueError("blocks must be a sequence of LifecycleBlockRef") from exc
    if any(not isinstance(block, LifecycleBlockRef) for block in block_refs):
        raise ValueError("blocks must contain only LifecycleBlockRef values")
    block_keys = {
        (block.identity_kind, block.block_id, block.allocation_generation)
        for block in block_refs
    }
    if len(block_keys) != len(block_refs):
        raise ValueError("blocks cannot contain duplicate allocation references")

    for name, value in {
        "source": source,
        "operation_id": operation_id,
        "reason": reason,
        "source_tier": source_tier,
        "target_tier": target_tier,
    }.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")

    if parent_event_id is not None and (
        not isinstance(parent_event_id, str) or not parent_event_id
    ):
        raise ValueError("parent_event_id must be a non-empty string when provided")

    _validate_event_semantics(action, status, parent_event_id)
    _validate_action_metadata(
        action,
        status,
        binding_kind=binding_kind,
        binding_id=binding_id,
        mapping_id=mapping_id,
        content_handle=content_handle,
        lease_id=lease_id,
        registered_timestamp_ns=registered_timestamp_ns,
        deadline_timestamp_ns=deadline_timestamp_ns,
        observation_timestamp_ns=observation_timestamp_ns,
    )
    _validate_action_blocks(action, block_refs)

    if timestamp_ns is None:
        if action == "lease" and status == "scheduled":
            assert registered_timestamp_ns is not None
            timestamp_ns = registered_timestamp_ns
        elif action == "lease":
            assert observation_timestamp_ns is not None
            timestamp_ns = observation_timestamp_ns
        else:
            timestamp_ns = time.monotonic_ns()
    _validate_nonnegative_timestamp("timestamp_ns", timestamp_ns)
    if action == "lease" and status == "scheduled":
        if timestamp_ns != registered_timestamp_ns:
            raise ValueError(
                "lease scheduled timestamp_ns must equal registered_timestamp_ns"
            )
    elif action == "lease" and timestamp_ns != observation_timestamp_ns:
        raise ValueError(
            "lease terminal timestamp_ns must equal observation_timestamp_ns"
        )

    byte_count = sum(block.byte_count for block in block_refs)
    if observed_byte_count is not None and (
        type(observed_byte_count) is not int or observed_byte_count < 0
    ):
        raise ValueError("observed_byte_count must be non-negative")
    if status == "scheduled" and observed_byte_count is not None:
        raise ValueError("scheduled events cannot carry observed bytes")
    if status != "scheduled" and observed_byte_count is None:
        raise ValueError("completed and terminal events require observed bytes")
    if status == "completed" and observed_byte_count != byte_count:
        raise ValueError(
            "completed events require observed bytes equal to declared bytes"
        )
    if (
        action in _SEQUENCED_ACTIONS
        and status in {"failed", "cancelled"}
        and observed_byte_count is not None
        and observed_byte_count > byte_count
    ):
        raise ValueError(
            "failed and cancelled events require observed bytes within declared bytes"
        )

    if event_id is None:
        event_id = f"{operation_id}:{status}"
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("event_id must be a non-empty string")

    row: dict[str, Any] = {
        "time": time.time(),
        "event": "kv_lifecycle",
        "schema_version": LIFECYCLE_EVENT_SCHEMA,
        "event_id": event_id,
        "parent_event_id": parent_event_id,
        "run_id": identity.run_id,
        "phase": identity.phase,
        "source": source,
        "workflow_id": identity.workflow_id,
        "request_id": identity.request_id,
        "operation_id": operation_id,
        "action": action,
        "status": status,
        "reason": reason,
        "timestamp_ns": timestamp_ns,
        "source_tier": source_tier,
        "target_tier": target_tier,
        "blocks": [asdict(block) for block in block_refs],
        "block_count": len(block_refs),
        "byte_count": byte_count,
        "observed_byte_count": observed_byte_count,
        "binding_kind": binding_kind,
        "binding_id": binding_id,
        "mapping_id": mapping_id,
        "content_handle": content_handle,
        "lease_id": lease_id,
        "registered_timestamp_ns": registered_timestamp_ns,
        "deadline_timestamp_ns": deadline_timestamp_ns,
        "observation_timestamp_ns": observation_timestamp_ns,
        "trace_id": identity.trace_id,
        "accounting_trace_id": identity.trace_id,
    }
    if extra:
        overlap = row.keys() & extra.keys()
        if overlap:
            raise ValueError(
                "extra fields cannot replace canonical fields: "
                + ",".join(sorted(overlap))
            )
        row.update(extra)

    _append_jsonl(identity.trace_file, row)
    return event_id


def _validate_event_semantics(
    action: str,
    status: str,
    parent_event_id: str | None,
) -> None:
    if action in _SEQUENCED_ACTIONS:
        if status not in _SEQUENCED_STATUSES:
            raise ValueError(f"unsupported sequenced status: {status}")
        if status == "scheduled" and parent_event_id is not None:
            if action in _TRANSFER_ACTIONS:
                raise ValueError("scheduled transfer cannot have a parent event")
        elif status == "scheduled" and parent_event_id is None and action == "lease":
            raise ValueError("scheduled lease requires its binding parent event")
        if status != "scheduled" and not parent_event_id:
            raise ValueError("sequenced terminal requires a parent event")
        return
    if action in _ATOMIC_ACTIONS:
        if status != "completed":
            raise ValueError("atomic actions must use completed status")
        if action == "allocate":
            if parent_event_id is not None:
                raise ValueError("allocate cannot have a parent event")
        elif parent_event_id is None:
            raise ValueError(f"{action} requires a parent event")
        return
    raise ValueError(f"unsupported lifecycle action: {action}")


def _validate_action_blocks(
    action: str,
    blocks: tuple[LifecycleBlockRef, ...],
) -> None:
    if not blocks:
        raise ValueError(f"{action} requires at least one physical block reference")
    if any(block.identity_kind != "physical_slot" for block in blocks):
        raise ValueError(f"{action} requires physical_slot block references")

    if action in _ATOMIC_ACTIONS | _LEASE_ACTIONS and len(blocks) != 1:
        raise ValueError(f"{action} requires exactly one physical block reference")
    byte_count = sum(block.byte_count for block in blocks)
    if action in _PHYSICAL_ACTIONS and byte_count <= 0:
        raise ValueError(f"{action} requires positive allocation capacity")
    logical_actions = _MAPPING_ACTIONS | _BINDING_ACTIONS | _LEASE_ACTIONS
    if action in logical_actions and byte_count != 0:
        raise ValueError(f"{action} requires a zero-byte physical block reference")
    if action in _TRANSFER_ACTIONS and byte_count <= 0:
        raise ValueError(f"{action} requires positive transfer bytes")


def _validate_action_metadata(
    action: str,
    status: str,
    *,
    binding_kind: str | None,
    binding_id: str | None,
    mapping_id: str | None,
    content_handle: str | None,
    lease_id: str | None,
    registered_timestamp_ns: int | None,
    deadline_timestamp_ns: int | None,
    observation_timestamp_ns: int | None,
) -> None:
    metadata = {
        "binding_kind": binding_kind,
        "binding_id": binding_id,
        "mapping_id": mapping_id,
        "content_handle": content_handle,
        "lease_id": lease_id,
        "registered_timestamp_ns": registered_timestamp_ns,
        "deadline_timestamp_ns": deadline_timestamp_ns,
        "observation_timestamp_ns": observation_timestamp_ns,
    }
    allowed: set[str] = set()

    if action in _MAPPING_ACTIONS:
        allowed = {"mapping_id", "content_handle"}
        _validate_nonempty_string("mapping_id", mapping_id)
        _validate_nonempty_string("content_handle", content_handle)
    elif action in _BINDING_ACTIONS:
        allowed = {"binding_kind", "binding_id"}
        if binding_kind not in _BINDING_KINDS:
            raise ValueError("binding_kind must be 'request' or 'workflow_retention'")
        _validate_nonempty_string("binding_id", binding_id)
    elif action == "lease":
        allowed = {
            "binding_kind",
            "binding_id",
            "lease_id",
            "registered_timestamp_ns",
            "deadline_timestamp_ns",
            "observation_timestamp_ns",
        }
        if binding_kind != "workflow_retention":
            raise ValueError("lease requires binding_kind='workflow_retention'")
        _validate_nonempty_string("binding_id", binding_id)
        _validate_nonempty_string("lease_id", lease_id)
        if status == "scheduled":
            _validate_nonnegative_timestamp(
                "registered_timestamp_ns", registered_timestamp_ns
            )
            _validate_nonnegative_timestamp(
                "deadline_timestamp_ns", deadline_timestamp_ns
            )
            assert registered_timestamp_ns is not None
            assert deadline_timestamp_ns is not None
            if deadline_timestamp_ns < registered_timestamp_ns:
                raise ValueError(
                    "deadline_timestamp_ns must not precede registered_timestamp_ns"
                )
            if observation_timestamp_ns is not None:
                raise ValueError(
                    "scheduled lease cannot carry observation_timestamp_ns"
                )
        else:
            _validate_nonnegative_timestamp(
                "observation_timestamp_ns", observation_timestamp_ns
            )
            if registered_timestamp_ns is not None or deadline_timestamp_ns is not None:
                raise ValueError(
                    "lease terminal cannot replace scheduled registration timestamps"
                )

    unexpected = sorted(
        name
        for name, value in metadata.items()
        if name not in allowed and value is not None
    )
    if unexpected:
        raise ValueError(
            f"{action} cannot carry canonical metadata: {','.join(unexpected)}"
        )


def _validate_nonempty_string(name: str, value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _validate_nonnegative_timestamp(name: str, value: object) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _append_jsonl(path: str, row: Mapping[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    payload = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        written = 0
        while written < len(payload):
            count = os.write(fd, payload[written:])
            if count <= 0:
                raise OSError("failed to append lifecycle trace")
            written += count
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
