"""Exact event-conservation checks for KV lifecycle measurements.

The auditor intentionally refuses to infer missing identifiers or byte counts.
That makes legacy traces useful as evidence of an instrumentation gap without
silently upgrading them into paper-quality accounting records.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

CANONICAL_EVENT_SCHEMA = "kv_lifecycle_event_v2"
TRANSFER_ACTIONS = frozenset({"save", "load", "prefetch"})
PHYSICAL_ACTIONS = frozenset({"allocate", "evict"})
MAPPING_ACTIONS = frozenset({"map", "unmap"})
BINDING_ACTIONS = frozenset({"bind", "release"})
LEASE_ACTIONS = frozenset({"lease"})
ATOMIC_ACTIONS = PHYSICAL_ACTIONS | MAPPING_ACTIONS | BINDING_ACTIONS
ALL_ACTIONS = TRANSFER_ACTIONS | ATOMIC_ACTIONS | LEASE_ACTIONS
REQUIRED_ACTIONS = tuple(sorted(ALL_ACTIONS))
TRANSFER_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_ACTION_METADATA_FIELDS = (
    "binding_kind",
    "binding_id",
    "mapping_id",
    "content_handle",
    "lease_id",
    "registered_timestamp_ns",
    "deadline_timestamp_ns",
    "observation_timestamp_ns",
)

_REQUIRED_FIELDS = (
    "schema_version",
    "event_id",
    "parent_event_id",
    "run_id",
    "phase",
    "source",
    "workflow_id",
    "request_id",
    "operation_id",
    "action",
    "status",
    "reason",
    "timestamp_ns",
    "source_tier",
    "target_tier",
    "blocks",
    "block_count",
    "byte_count",
    "observed_byte_count",
)


class _Issues:
    """Bound issue samples while retaining exact per-code counts."""

    def __init__(self, sample_limit: int = 5) -> None:
        self.counts: Counter[str] = Counter()
        self.samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.sample_limit = sample_limit

    def add(self, code: str, row_index: int | None, detail: str) -> None:
        self.counts[code] += 1
        if len(self.samples[code]) < self.sample_limit:
            self.samples[code].append({"row_index": row_index, "detail": detail})

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": sum(self.counts.values()),
            "by_code": dict(sorted(self.counts.items())),
            "samples": dict(sorted(self.samples.items())),
        }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL trace and preserve a useful error location."""

    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: event must be an object")
            rows.append(row)
    return rows


def _valid_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _resource_tuple(row: Mapping[str, Any]) -> tuple[Any, ...]:
    blocks = row.get("blocks")
    normalized_blocks = None
    if isinstance(blocks, list):
        normalized_blocks = tuple(
            (
                block.get("block_id"),
                block.get("identity_kind"),
                block.get("allocation_generation"),
                block.get("byte_count"),
            )
            if isinstance(block, Mapping)
            else None
            for block in blocks
        )
    return (
        row.get("block_count"),
        row.get("byte_count"),
        normalized_blocks,
    )


def _lineage_tuple(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row["run_id"]),
        str(row["phase"]),
        str(row["workflow_id"]),
        str(row["request_id"]),
    )


def _block_identity(block: Mapping[str, Any]) -> tuple[str, int]:
    return (str(block["block_id"]), int(block["allocation_generation"]))


def _allocation_key(
    row: Mapping[str, Any],
    tier: str,
    block: Mapping[str, Any] | None = None,
) -> tuple[str, str, str, str, int]:
    selected = row["blocks"][0] if block is None else block
    return (
        str(row["run_id"]),
        str(row["phase"]),
        tier,
        str(selected["block_id"]),
        int(selected["allocation_generation"]),
    )


def _binding_key(row: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    return (*_lineage_tuple(row), str(row["binding_id"]))


def _mapping_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(row["run_id"]),
        str(row["phase"]),
        str(row["mapping_id"]),
    )


def _lease_key(row: Mapping[str, Any]) -> tuple[str, str, str, str, str, str]:
    return (*_binding_key(row), str(row["lease_id"]))


def _key_label(key: tuple[Any, ...]) -> str:
    return "/".join(map(str, key))


def audit_events(
    rows: Iterable[Mapping[str, Any]],
    *,
    required_actions: Sequence[str] = REQUIRED_ACTIONS,
    source: str | None = None,
) -> dict[str, Any]:
    """Audit the strict v2 lifecycle ledger without repairing missing data."""

    materialized = list(rows)
    issues = _Issues()
    event_ids: set[str] = set()
    actions: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    operations: dict[
        tuple[str, str, str, str, str],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    allocation_opens: dict[
        tuple[str, str, str, str, int],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    allocation_evicts: dict[
        tuple[str, str, str, str, int],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    mapping_opens: dict[
        tuple[str, str, str],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    mapping_closes: dict[
        tuple[str, str, str],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    binding_opens: dict[
        tuple[str, str, str, str, str],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    binding_releases: dict[
        tuple[str, str, str, str, str],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    lease_operations: dict[
        tuple[str, str, str, str, str, str],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    save_allocations: dict[
        tuple[str, str, str, str, int], tuple[int, Mapping[str, Any]]
    ] = {}
    structurally_valid_rows = 0

    for index, row in enumerate(materialized, start=1):
        if not isinstance(row, Mapping):
            issues.add("invalid_event_row", index, "must be an object")
            continue
        missing = [field for field in _REQUIRED_FIELDS if field not in row]
        if missing:
            issues.add("missing_required_fields", index, ",".join(missing))
            continue

        row_valid = True
        if row.get("schema_version") != CANONICAL_EVENT_SCHEMA:
            issues.add("unsupported_schema", index, repr(row.get("schema_version")))
            row_valid = False

        for field in (
            "event_id",
            "run_id",
            "phase",
            "source",
            "workflow_id",
            "request_id",
            "operation_id",
            "reason",
            "source_tier",
            "target_tier",
        ):
            if not isinstance(row.get(field), str) or not row[field]:
                issues.add("invalid_identifier", index, field)
                row_valid = False

        parent_event_id = row.get("parent_event_id")
        if parent_event_id is not None and (
            not isinstance(parent_event_id, str) or not parent_event_id
        ):
            issues.add("invalid_parent_event_id", index, repr(parent_event_id))
            row_valid = False

        event_id = row.get("event_id")
        if isinstance(event_id, str) and event_id:
            if event_id in event_ids:
                issues.add("duplicate_event_id", index, event_id)
                row_valid = False
            event_ids.add(event_id)

        raw_action = row.get("action")
        raw_status = row.get("status")
        action = raw_action if isinstance(raw_action, str) else ""
        status = raw_status if isinstance(raw_status, str) else ""
        if action not in ALL_ACTIONS:
            issues.add("unknown_action", index, repr(raw_action))
            row_valid = False
        elif action in TRANSFER_ACTIONS | LEASE_ACTIONS:
            if status not in {"scheduled", *TRANSFER_TERMINAL_STATUSES}:
                issues.add("invalid_sequenced_status", index, repr(raw_status))
                row_valid = False
        elif status != "completed":
            issues.add("invalid_atomic_status", index, repr(raw_status))
            row_valid = False

        if not _valid_nonnegative_int(row.get("timestamp_ns")):
            issues.add("invalid_timestamp_ns", index, repr(row.get("timestamp_ns")))
            row_valid = False
        if not _valid_nonnegative_int(row.get("block_count")):
            issues.add("invalid_block_count", index, repr(row.get("block_count")))
            row_valid = False
        if not _valid_nonnegative_int(row.get("byte_count")):
            issues.add("invalid_byte_count", index, repr(row.get("byte_count")))
            row_valid = False

        observed = row.get("observed_byte_count")
        if status == "scheduled":
            if observed is not None:
                issues.add("unexpected_scheduled_observed_bytes", index, repr(observed))
                row_valid = False
        elif status in TRANSFER_TERMINAL_STATUSES:
            if not _valid_nonnegative_int(observed):
                issues.add("missing_observed_byte_count", index, repr(observed))
                row_valid = False
            elif _valid_nonnegative_int(row.get("byte_count")):
                declared = int(row["byte_count"])
                if int(observed) > declared:
                    issues.add(
                        "observed_byte_count_exceeds_declared",
                        index,
                        f"observed={observed} declared={declared}",
                    )
                    row_valid = False
                elif status == "completed" and int(observed) != declared:
                    mismatch_code = (
                        "transfer_observed_byte_mismatch"
                        if action in TRANSFER_ACTIONS
                        else "lease_observed_byte_mismatch"
                        if action == "lease"
                        else "lifecycle_observed_byte_mismatch"
                    )
                    issues.add(
                        mismatch_code,
                        index,
                        f"observed={observed} declared={declared}",
                    )
                    row_valid = False

        blocks = row.get("blocks")
        normalized_block_ids: list[tuple[str, int]] = []
        block_bytes = 0
        if not isinstance(blocks, list):
            issues.add("invalid_blocks", index, "must be a list")
            row_valid = False
        else:
            for block in blocks:
                if not isinstance(block, Mapping):
                    issues.add("invalid_block_ref", index, "must be an object")
                    row_valid = False
                    continue
                block_id = block.get("block_id")
                identity_kind = block.get("identity_kind")
                generation = block.get("allocation_generation")
                size = block.get("byte_count")
                if not isinstance(block_id, str) or not block_id:
                    issues.add("invalid_block_ref", index, "block_id")
                    row_valid = False
                if identity_kind != "physical_slot":
                    issues.add("invalid_block_ref", index, "identity_kind")
                    row_valid = False
                if not _valid_nonnegative_int(generation) or generation == 0:
                    issues.add("invalid_block_ref", index, "allocation_generation")
                    row_valid = False
                if not _valid_nonnegative_int(size):
                    issues.add("invalid_block_ref", index, "byte_count")
                    row_valid = False
                if (
                    isinstance(block_id, str)
                    and block_id
                    and identity_kind == "physical_slot"
                    and _valid_nonnegative_int(generation)
                ):
                    normalized_block_ids.append((block_id, int(generation)))
                if _valid_nonnegative_int(size):
                    block_bytes += int(size)

        if isinstance(blocks, list) and len(blocks) != row.get("block_count"):
            issues.add(
                "block_identity_count_mismatch",
                index,
                f"refs={len(blocks)} count={row.get('block_count')}",
            )
            row_valid = False
        if len(normalized_block_ids) != len(set(normalized_block_ids)):
            issues.add("duplicate_block_ref_in_event", index, "blocks")
            row_valid = False
        if _valid_nonnegative_int(row.get("byte_count")) and (
            block_bytes != row.get("byte_count")
        ):
            issues.add(
                "block_byte_count_mismatch",
                index,
                f"refs={block_bytes} total={row.get('byte_count')}",
            )
            row_valid = False

        if action in ATOMIC_ACTIONS | LEASE_ACTIONS and (
            not isinstance(blocks, list) or len(blocks) != 1
        ):
            issues.add("action_block_cardinality", index, f"action={action}")
            row_valid = False
        if action in PHYSICAL_ACTIONS and (
            not _valid_nonnegative_int(row.get("byte_count"))
            or int(row["byte_count"]) <= 0
        ):
            issues.add(
                "invalid_allocation_capacity", index, repr(row.get("byte_count"))
            )
            row_valid = False
        if (
            action in MAPPING_ACTIONS | BINDING_ACTIONS | LEASE_ACTIONS
            and row.get("byte_count") != 0
        ):
            issues.add("nonzero_logical_resource", index, repr(row.get("byte_count")))
            row_valid = False
        allowed_metadata: set[str] = set()
        if action in MAPPING_ACTIONS:
            allowed_metadata = {"mapping_id", "content_handle"}
        elif action in BINDING_ACTIONS:
            allowed_metadata = {"binding_kind", "binding_id"}
        elif action == "lease":
            allowed_metadata = {
                "binding_kind",
                "binding_id",
                "lease_id",
                "registered_timestamp_ns",
                "deadline_timestamp_ns",
                "observation_timestamp_ns",
            }
        unexpected_metadata = sorted(
            field
            for field in _ACTION_METADATA_FIELDS
            if field not in allowed_metadata and row.get(field) is not None
        )
        if unexpected_metadata:
            issues.add(
                "unexpected_action_metadata",
                index,
                f"action={action} fields={','.join(unexpected_metadata)}",
            )
            row_valid = False
        if action in MAPPING_ACTIONS:
            if not isinstance(row.get("mapping_id"), str) or not row["mapping_id"]:
                issues.add("invalid_mapping_id", index, repr(row.get("mapping_id")))
                row_valid = False
            if (
                not isinstance(row.get("content_handle"), str)
                or not row["content_handle"]
            ):
                issues.add(
                    "invalid_content_handle",
                    index,
                    repr(row.get("content_handle")),
                )
                row_valid = False
        if action in BINDING_ACTIONS | LEASE_ACTIONS and (
            not isinstance(row.get("binding_id"), str) or not row["binding_id"]
        ):
            issues.add("invalid_binding_id", index, repr(row.get("binding_id")))
            row_valid = False
        if action in BINDING_ACTIONS and row.get("binding_kind") not in (
            "request",
            "workflow_retention",
        ):
            issues.add("invalid_binding_kind", index, repr(row.get("binding_kind")))
            row_valid = False
        if action == "lease":
            if row.get("binding_kind") != "workflow_retention":
                issues.add(
                    "invalid_lease_binding_kind",
                    index,
                    repr(row.get("binding_kind")),
                )
                row_valid = False
            if not isinstance(row.get("lease_id"), str) or not row["lease_id"]:
                issues.add("invalid_lease_id", index, repr(row.get("lease_id")))
                row_valid = False
            if status == "scheduled":
                registered = row.get("registered_timestamp_ns")
                deadline = row.get("deadline_timestamp_ns")
                if (
                    not _valid_nonnegative_int(registered)
                    or not _valid_nonnegative_int(deadline)
                    or int(deadline) < int(registered or 0)
                ):
                    issues.add(
                        "invalid_lease_registration_timestamps",
                        index,
                        f"registered={registered} deadline={deadline}",
                    )
                    row_valid = False
                if registered != row.get("timestamp_ns"):
                    issues.add(
                        "lease_registration_timestamp_mismatch",
                        index,
                        f"registered={registered} timestamp={row.get('timestamp_ns')}",
                    )
                    row_valid = False
                if row.get("observation_timestamp_ns") is not None:
                    issues.add(
                        "unexpected_lease_observation_timestamp",
                        index,
                        repr(row.get("observation_timestamp_ns")),
                    )
                    row_valid = False
            elif not _valid_nonnegative_int(row.get("observation_timestamp_ns")):
                issues.add(
                    "invalid_lease_observation_timestamp",
                    index,
                    repr(row.get("observation_timestamp_ns")),
                )
                row_valid = False
            elif (
                row.get("registered_timestamp_ns") is not None
                or row.get("deadline_timestamp_ns") is not None
            ):
                issues.add(
                    "unexpected_lease_registration_timestamps",
                    index,
                    (
                        f"registered={row.get('registered_timestamp_ns')} "
                        f"deadline={row.get('deadline_timestamp_ns')}"
                    ),
                )
                row_valid = False
        if action in TRANSFER_ACTIONS and (
            not isinstance(blocks, list)
            or not blocks
            or not _valid_nonnegative_int(row.get("byte_count"))
            or int(row["byte_count"]) <= 0
        ):
            issues.add("invalid_transfer_resource", index, repr(row.get("byte_count")))
            row_valid = False

        requires_parent = action in {
            "evict",
            "map",
            "unmap",
            "bind",
            "release",
            "lease",
        } or (action in TRANSFER_ACTIONS and status in TRANSFER_TERMINAL_STATUSES)
        if requires_parent and parent_event_id is None:
            issues.add("missing_action_parent", index, str(action))
            row_valid = False
        if action == "allocate" and parent_event_id is not None:
            issues.add("unexpected_action_parent", index, str(parent_event_id))
            row_valid = False
        if (
            action in TRANSFER_ACTIONS
            and status == "scheduled"
            and parent_event_id is not None
        ):
            issues.add("unexpected_action_parent", index, str(parent_event_id))
            row_valid = False

        if not row_valid:
            continue

        structurally_valid_rows += 1
        assert isinstance(event_id, str)
        assert isinstance(action, str)
        assert isinstance(status, str)
        actions[action] += 1
        statuses[status] += 1
        totals[action]["events"] += 1
        totals[action]["blocks"] += int(row["block_count"])
        totals[action]["bytes"] += int(row["byte_count"])
        totals[action][f"{status}_events"] += 1
        totals[action][f"{status}_blocks"] += int(row["block_count"])
        totals[action][f"{status}_bytes"] += int(row["byte_count"])

        if action in TRANSFER_ACTIONS:
            operation_key = (*_lineage_tuple(row), str(row["operation_id"]))
            operations[operation_key].append((index, row))
        elif action == "allocate":
            key = _allocation_key(row, str(row["target_tier"]))
            allocation_opens[key].append((index, row))
            if len(allocation_opens[key]) > 1:
                issues.add("duplicate_physical_allocation", index, _key_label(key))
        elif action == "evict":
            key = _allocation_key(row, str(row["source_tier"]))
            allocation_evicts[key].append((index, row))
            if len(allocation_evicts[key]) > 1:
                issues.add("duplicate_physical_evict", index, _key_label(key))
        elif action == "map":
            key = _mapping_key(row)
            mapping_opens[key].append((index, row))
            if len(mapping_opens[key]) > 1:
                issues.add("duplicate_content_map", index, _key_label(key))
        elif action == "unmap":
            key = _mapping_key(row)
            mapping_closes[key].append((index, row))
            if len(mapping_closes[key]) > 1:
                issues.add("duplicate_content_unmap", index, _key_label(key))
        elif action == "bind":
            key = _binding_key(row)
            binding_opens[key].append((index, row))
            if len(binding_opens[key]) > 1:
                issues.add("duplicate_binding_open", index, _key_label(key))
        elif action == "release":
            key = _binding_key(row)
            binding_releases[key].append((index, row))
            if len(binding_releases[key]) > 1:
                issues.add("duplicate_binding_release", index, _key_label(key))
        elif action == "lease":
            lease_operations[_lease_key(row)].append((index, row))

    allocation_by_event_id = {
        str(row["event_id"]): (key, index, row)
        for key, entries in allocation_opens.items()
        for index, row in entries[:1]
    }
    matched_evicts: dict[
        tuple[str, str, str, str, int], tuple[int, Mapping[str, Any]]
    ] = {}
    allocation_keys = set(allocation_opens) | set(allocation_evicts)
    for key in sorted(allocation_keys):
        opens = allocation_opens.get(key, [])
        evicts = allocation_evicts.get(key, [])
        if not opens:
            issues.add("evict_without_allocation", evicts[0][0], _key_label(key))
            continue
        if not evicts:
            issues.add("missing_physical_evict", opens[0][0], _key_label(key))
            continue
        opened_index, opened = opens[0]
        evicted_index, evicted = evicts[0]
        matched_evicts[key] = (evicted_index, evicted)
        if evicted.get("parent_event_id") != opened["event_id"]:
            issues.add("physical_evict_parent_mismatch", evicted_index, _key_label(key))
        if _resource_tuple(opened) != _resource_tuple(evicted):
            issues.add(
                "physical_evict_resource_mismatch", evicted_index, _key_label(key)
            )
        if _lineage_tuple(opened) != _lineage_tuple(evicted):
            issues.add(
                "physical_allocation_lineage_mismatch",
                evicted_index,
                _key_label(key),
            )
        if int(evicted["timestamp_ns"]) < int(opened["timestamp_ns"]):
            issues.add(
                "physical_allocation_time_reversal", evicted_index, _key_label(key)
            )

    slot_lifetimes: dict[
        tuple[str, str, str, str],
        list[tuple[tuple[str, str, str, str, int], int, Mapping[str, Any]]],
    ] = defaultdict(list)
    for key, entries in allocation_opens.items():
        if entries:
            slot_lifetimes[key[:-1]].append((key, entries[0][0], entries[0][1]))
    for slot_key, lifetimes in slot_lifetimes.items():
        lifetimes.sort(key=lambda item: (int(item[2]["timestamp_ns"]), item[0][-1]))
        for previous, current in zip(lifetimes, lifetimes[1:]):
            previous_key, _, previous_row = previous
            current_key, current_index, current_row = current
            if current_key[-1] <= previous_key[-1]:
                issues.add(
                    "allocation_generation_regression",
                    current_index,
                    _key_label((*slot_key, previous_key[-1], current_key[-1])),
                )
            previous_evict = matched_evicts.get(previous_key)
            if previous_evict is None or int(previous_evict[1]["timestamp_ns"]) > int(
                current_row["timestamp_ns"]
            ):
                issues.add(
                    "allocation_reuse_before_evict",
                    current_index,
                    _key_label(current_key),
                )

    mapping_allocation_keys: dict[
        tuple[str, str, str], tuple[str, str, str, str, int]
    ] = {}
    mapping_keys = set(mapping_opens) | set(mapping_closes)
    for key in sorted(mapping_keys):
        opens = mapping_opens.get(key, [])
        closes = mapping_closes.get(key, [])
        if not opens:
            issues.add("unmap_without_content_map", closes[0][0], _key_label(key))
            continue
        opened_index, opened = opens[0]
        parent = allocation_by_event_id.get(str(opened.get("parent_event_id")))
        if parent is None:
            issues.add(
                "content_map_allocation_parent_mismatch", opened_index, _key_label(key)
            )
        else:
            allocation_key, _, allocation = parent
            mapping_allocation_keys[key] = allocation_key
            if (
                _block_identity(opened["blocks"][0])
                != _block_identity(allocation["blocks"][0])
                or opened["run_id"] != allocation["run_id"]
                or opened["phase"] != allocation["phase"]
                or opened["source_tier"] != allocation["target_tier"]
            ):
                issues.add(
                    "content_map_allocation_resource_mismatch",
                    opened_index,
                    _key_label(key),
                )
            if int(opened["timestamp_ns"]) < int(allocation["timestamp_ns"]):
                issues.add(
                    "content_map_before_allocation", opened_index, _key_label(key)
                )

        if not closes:
            issues.add("missing_content_unmap", opened_index, _key_label(key))
            continue
        closed_index, closed = closes[0]
        if closed.get("parent_event_id") != opened["event_id"]:
            issues.add("content_unmap_parent_mismatch", closed_index, _key_label(key))
        if _resource_tuple(opened) != _resource_tuple(closed):
            issues.add("content_unmap_resource_mismatch", closed_index, _key_label(key))
        if closed["content_handle"] != opened["content_handle"] or _lineage_tuple(
            closed
        ) != _lineage_tuple(opened):
            issues.add(
                "content_mapping_identity_mismatch", closed_index, _key_label(key)
            )
        if int(closed["timestamp_ns"]) < int(opened["timestamp_ns"]):
            issues.add("content_mapping_time_reversal", closed_index, _key_label(key))

    binding_by_event_id: dict[
        str, tuple[tuple[str, str, str, str, str], int, Mapping[str, Any]]
    ] = {}
    binding_allocation_keys: dict[
        tuple[str, str, str, str, str], tuple[str, str, str, str, int]
    ] = {}
    binding_keys = set(binding_opens) | set(binding_releases)
    for key in sorted(binding_keys):
        opens = binding_opens.get(key, [])
        releases = binding_releases.get(key, [])
        if not opens:
            issues.add("release_without_binding", releases[0][0], _key_label(key))
            continue
        opened_index, opened = opens[0]
        binding_by_event_id[str(opened["event_id"])] = (key, opened_index, opened)
        parent = allocation_by_event_id.get(str(opened.get("parent_event_id")))
        if parent is None:
            issues.add(
                "binding_allocation_parent_mismatch", opened_index, _key_label(key)
            )
        else:
            allocation_key, _, allocation = parent
            binding_allocation_keys[key] = allocation_key
            binding_block = opened["blocks"][0]
            allocation_block = allocation["blocks"][0]
            if (
                _block_identity(binding_block) != _block_identity(allocation_block)
                or opened["run_id"] != allocation["run_id"]
                or opened["phase"] != allocation["phase"]
                or opened["source_tier"] != allocation["target_tier"]
            ):
                issues.add(
                    "binding_allocation_resource_mismatch",
                    opened_index,
                    _key_label(key),
                )
            if int(opened["timestamp_ns"]) < int(allocation["timestamp_ns"]):
                issues.add("binding_before_allocation", opened_index, _key_label(key))

        if not releases:
            issues.add("missing_binding_release", opened_index, _key_label(key))
            continue
        released_index, released = releases[0]
        if released.get("parent_event_id") != opened["event_id"]:
            issues.add(
                "binding_release_parent_mismatch", released_index, _key_label(key)
            )
        if _resource_tuple(opened) != _resource_tuple(released):
            issues.add(
                "binding_release_resource_mismatch", released_index, _key_label(key)
            )
        if released["binding_kind"] != opened["binding_kind"]:
            issues.add("binding_kind_mismatch", released_index, _key_label(key))
        if int(released["timestamp_ns"]) < int(opened["timestamp_ns"]):
            issues.add("binding_time_reversal", released_index, _key_label(key))

    lease_terminals_by_binding: dict[
        tuple[str, str, str, str, str],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    for key, lease_rows in lease_operations.items():
        scheduled = [item for item in lease_rows if item[1]["status"] == "scheduled"]
        terminals = [
            item
            for item in lease_rows
            if item[1]["status"] in TRANSFER_TERMINAL_STATUSES
        ]
        label = _key_label(key)
        if len(scheduled) != 1:
            issues.add(
                "lease_scheduled_cardinality",
                lease_rows[0][0],
                f"{label}: {len(scheduled)}",
            )
        if len(terminals) != 1:
            issues.add(
                "lease_terminal_cardinality",
                lease_rows[0][0],
                f"{label}: {len(terminals)}",
            )
        if len(scheduled) != 1:
            continue
        scheduled_index, scheduled_row = scheduled[0]
        binding_key = key[:-1]
        binding_parent = binding_by_event_id.get(
            str(scheduled_row.get("parent_event_id"))
        )
        if binding_parent is None or binding_parent[0] != binding_key:
            issues.add("lease_binding_parent_mismatch", scheduled_index, label)
        else:
            binding_row = binding_parent[2]
            if binding_row["binding_kind"] != "workflow_retention":
                issues.add("lease_requires_retention_binding", scheduled_index, label)
            if _resource_tuple(binding_row) != _resource_tuple(scheduled_row):
                issues.add("lease_binding_resource_mismatch", scheduled_index, label)
            if int(scheduled_row["timestamp_ns"]) < int(binding_row["timestamp_ns"]):
                issues.add("lease_before_binding", scheduled_index, label)
        if len(terminals) != 1:
            continue
        terminal_index, terminal_row = terminals[0]
        lease_terminals_by_binding[binding_key].append((terminal_index, terminal_row))
        if terminal_row.get("parent_event_id") != scheduled_row["event_id"]:
            issues.add("lease_parent_mismatch", terminal_index, label)
        if terminal_row["operation_id"] != scheduled_row["operation_id"]:
            issues.add("lease_operation_mismatch", terminal_index, label)
        if _resource_tuple(terminal_row) != _resource_tuple(scheduled_row):
            issues.add("lease_resource_mismatch", terminal_index, label)
        if int(terminal_row["timestamp_ns"]) < int(scheduled_row["timestamp_ns"]):
            issues.add("lease_time_reversal", terminal_index, label)
        observation = int(terminal_row["observation_timestamp_ns"])
        registered = int(scheduled_row["registered_timestamp_ns"])
        deadline = int(scheduled_row["deadline_timestamp_ns"])
        if observation != int(terminal_row["timestamp_ns"]):
            issues.add("lease_observation_timestamp_mismatch", terminal_index, label)
        if observation < registered:
            issues.add("lease_observation_before_registration", terminal_index, label)
        if terminal_row["status"] == "completed" and observation < deadline:
            issues.add("lease_completed_before_deadline", terminal_index, label)

    ordering_issue_codes: set[str] = set()

    def add_ordering_issue(code: str, index: int, detail: str) -> None:
        ordering_issue_codes.add(code)
        issues.add(code, index, detail)

    for mapping_key, opens in mapping_opens.items():
        if not opens:
            continue
        allocation_key = mapping_allocation_keys.get(mapping_key)
        evict = matched_evicts.get(allocation_key) if allocation_key else None
        closes = mapping_closes.get(mapping_key, [])
        if not closes:
            if evict is not None:
                add_ordering_issue(
                    "physical_evict_with_live_mapping",
                    evict[0],
                    _key_label(mapping_key),
                )
            continue
        closed_index, closed = closes[0]
        if evict is not None and int(evict[1]["timestamp_ns"]) < int(
            closed["timestamp_ns"]
        ):
            add_ordering_issue(
                "physical_evict_before_content_unmap",
                evict[0],
                _key_label(mapping_key),
            )

    for binding_key, opens in binding_opens.items():
        if not opens:
            continue
        releases = binding_releases.get(binding_key, [])
        allocation_key = binding_allocation_keys.get(binding_key)
        evict = matched_evicts.get(allocation_key) if allocation_key else None
        if not releases:
            if evict is not None:
                add_ordering_issue(
                    "physical_evict_with_live_binding",
                    evict[0],
                    _key_label(binding_key),
                )
            continue
        released_index, released = releases[0]
        terminals = lease_terminals_by_binding.get(binding_key, [])
        scheduled_lease_ids = {
            str(row["event_id"])
            for key, lease_rows in lease_operations.items()
            if key[:-1] == binding_key
            for _, row in lease_rows
            if row["status"] == "scheduled"
        }
        if len(terminals) < len(scheduled_lease_ids):
            add_ordering_issue(
                "binding_released_with_live_lease",
                released_index,
                _key_label(binding_key),
            )
        for terminal_index, terminal in terminals:
            if int(released["timestamp_ns"]) < int(terminal["timestamp_ns"]):
                add_ordering_issue(
                    "binding_released_before_lease_terminal",
                    released_index,
                    str(terminal["event_id"]),
                )
        if evict is not None and int(evict[1]["timestamp_ns"]) < int(
            released["timestamp_ns"]
        ):
            add_ordering_issue(
                "physical_evict_before_binding_release",
                evict[0],
                _key_label(binding_key),
            )

    bindings_by_allocation: dict[
        tuple[str, str, str, str, int],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    for binding_key, allocation_key in binding_allocation_keys.items():
        releases = binding_releases.get(binding_key, [])
        if releases:
            bindings_by_allocation[allocation_key].append(releases[0])
    mappings_by_allocation: dict[
        tuple[str, str, str, str, int],
        list[tuple[int, Mapping[str, Any]]],
    ] = defaultdict(list)
    for mapping_key, allocation_key in mapping_allocation_keys.items():
        closes = mapping_closes.get(mapping_key, [])
        if closes:
            mappings_by_allocation[allocation_key].append(closes[0])
    for allocation_key, releases in bindings_by_allocation.items():
        mapping_closes_for_allocation = mappings_by_allocation.get(allocation_key, [])
        if releases and mapping_closes_for_allocation:
            latest_release = max(
                releases, key=lambda item: int(item[1]["timestamp_ns"])
            )
            earliest_unmap = min(
                mapping_closes_for_allocation,
                key=lambda item: int(item[1]["timestamp_ns"]),
            )
            if int(earliest_unmap[1]["timestamp_ns"]) < int(
                latest_release[1]["timestamp_ns"]
            ):
                add_ordering_issue(
                    "content_unmapped_before_binding_release",
                    earliest_unmap[0],
                    _key_label(allocation_key),
                )

    payload_bytes = {
        action: {"declared": 0, "observed": 0} for action in sorted(TRANSFER_ACTIONS)
    }
    for operation_key, operation_rows in operations.items():
        scheduled = [
            item for item in operation_rows if item[1]["status"] == "scheduled"
        ]
        terminals = [
            item
            for item in operation_rows
            if item[1]["status"] in TRANSFER_TERMINAL_STATUSES
        ]
        label = _key_label(operation_key)
        if len(scheduled) != 1:
            issues.add(
                "transfer_scheduled_cardinality",
                operation_rows[0][0],
                f"{label}: {len(scheduled)}",
            )
        if len(terminals) != 1:
            issues.add(
                "transfer_terminal_cardinality",
                operation_rows[0][0],
                f"{label}: {len(terminals)}",
            )
        action_set = {str(item[1]["action"]) for item in operation_rows}
        if len(action_set) != 1:
            issues.add(
                "transfer_action_mismatch",
                operation_rows[0][0],
                f"{label}: {sorted(action_set)}",
            )
        if len(scheduled) != 1:
            continue
        scheduled_index, scheduled_row = scheduled[0]
        action_name = str(scheduled_row["action"])
        payload_bytes[action_name]["declared"] += int(scheduled_row["byte_count"])
        terminal_row = terminals[0][1] if len(terminals) == 1 else None
        if terminal_row is not None:
            payload_bytes[action_name]["observed"] += int(
                terminal_row["observed_byte_count"]
            )
            terminal_index = terminals[0][0]
            if terminal_row.get("parent_event_id") != scheduled_row["event_id"]:
                issues.add("transfer_parent_mismatch", terminal_index, label)
            if _resource_tuple(scheduled_row) != _resource_tuple(terminal_row):
                issues.add("transfer_resource_mismatch", terminal_index, label)
            if (
                terminal_row["source_tier"] != scheduled_row["source_tier"]
                or terminal_row["target_tier"] != scheduled_row["target_tier"]
            ):
                issues.add("transfer_tier_mismatch", terminal_index, label)
            if int(terminal_row["timestamp_ns"]) < int(scheduled_row["timestamp_ns"]):
                issues.add("transfer_time_reversal", terminal_index, label)

        tier = str(
            scheduled_row["target_tier"]
            if action_name == "save"
            else scheduled_row["source_tier"]
        )
        for block in scheduled_row["blocks"]:
            key = _allocation_key(scheduled_row, tier, block)
            opens = allocation_opens.get(key, [])
            if not opens:
                issues.add(
                    "transfer_without_allocation", scheduled_index, _key_label(key)
                )
                continue
            allocation = opens[0][1]
            capacity = int(allocation["blocks"][0]["byte_count"])
            if int(block["byte_count"]) > capacity:
                issues.add(
                    "transfer_payload_exceeds_allocation",
                    scheduled_index,
                    (
                        f"{_key_label(key)}: payload={block['byte_count']} "
                        f"capacity={capacity}"
                    ),
                )
            if int(scheduled_row["timestamp_ns"]) < int(allocation["timestamp_ns"]):
                add_ordering_issue(
                    "transfer_before_allocation",
                    scheduled_index,
                    _key_label(key),
                )
            if action_name == "save":
                if key in save_allocations:
                    issues.add(
                        "duplicate_save_allocation", scheduled_index, _key_label(key)
                    )
                else:
                    save_allocations[key] = (scheduled_index, scheduled_row)
            evict = matched_evicts.get(key)
            if (
                evict is not None
                and terminal_row is not None
                and int(evict[1]["timestamp_ns"]) < int(terminal_row["timestamp_ns"])
            ):
                add_ordering_issue(
                    "physical_evict_before_transfer_terminal",
                    evict[0],
                    _key_label(key),
                )

    required = tuple(dict.fromkeys(required_actions))
    unknown_required = sorted(set(required) - set(REQUIRED_ACTIONS))
    if unknown_required:
        raise ValueError("unknown required action(s): " + ",".join(unknown_required))
    missing_actions = sorted(set(required) - set(actions))
    for action in missing_actions:
        issues.add("missing_required_action", None, action)

    issue_dict = issues.to_dict()
    issue_codes = set(issue_dict["by_code"])
    canonical_codes = {
        "invalid_event_row",
        "missing_required_fields",
        "unsupported_schema",
        "invalid_identifier",
        "invalid_parent_event_id",
        "invalid_timestamp_ns",
        "invalid_block_count",
        "invalid_byte_count",
        "unexpected_scheduled_observed_bytes",
        "missing_observed_byte_count",
        "observed_byte_count_exceeds_declared",
        "invalid_blocks",
        "invalid_block_ref",
        "invalid_mapping_id",
        "invalid_content_handle",
        "invalid_binding_id",
        "invalid_binding_kind",
        "invalid_lease_id",
        "invalid_lease_binding_kind",
        "invalid_lease_registration_timestamps",
        "invalid_lease_observation_timestamp",
        "lease_registration_timestamp_mismatch",
        "unexpected_lease_observation_timestamp",
        "unexpected_lease_registration_timestamps",
    }
    physical_codes = {
        "duplicate_physical_allocation",
        "duplicate_physical_evict",
        "evict_without_allocation",
        "missing_physical_evict",
        "physical_evict_parent_mismatch",
        "physical_evict_resource_mismatch",
        "physical_allocation_lineage_mismatch",
        "physical_allocation_time_reversal",
        "allocation_generation_regression",
        "allocation_reuse_before_evict",
    }
    mapping_codes = {
        "duplicate_content_map",
        "duplicate_content_unmap",
        "unmap_without_content_map",
        "missing_content_unmap",
        "content_map_allocation_parent_mismatch",
        "content_map_allocation_resource_mismatch",
        "content_map_before_allocation",
        "content_unmap_parent_mismatch",
        "content_unmap_resource_mismatch",
        "content_mapping_identity_mismatch",
        "content_mapping_time_reversal",
    }
    binding_codes = {
        "duplicate_binding_open",
        "duplicate_binding_release",
        "release_without_binding",
        "missing_binding_release",
        "binding_allocation_parent_mismatch",
        "binding_allocation_resource_mismatch",
        "binding_before_allocation",
        "binding_release_parent_mismatch",
        "binding_release_resource_mismatch",
        "binding_kind_mismatch",
        "binding_time_reversal",
    }
    lease_codes = {
        "lease_scheduled_cardinality",
        "lease_terminal_cardinality",
        "lease_binding_parent_mismatch",
        "lease_binding_resource_mismatch",
        "lease_requires_retention_binding",
        "lease_before_binding",
        "lease_parent_mismatch",
        "lease_operation_mismatch",
        "lease_resource_mismatch",
        "lease_time_reversal",
        "lease_observation_timestamp_mismatch",
        "lease_observation_before_registration",
        "lease_completed_before_deadline",
        "lease_observed_byte_mismatch",
    }
    transfer_codes = {
        "transfer_scheduled_cardinality",
        "transfer_terminal_cardinality",
        "transfer_action_mismatch",
        "transfer_parent_mismatch",
        "transfer_resource_mismatch",
        "transfer_tier_mismatch",
        "transfer_time_reversal",
        "transfer_observed_byte_mismatch",
        "transfer_without_allocation",
        "duplicate_save_allocation",
    }
    byte_codes = {
        "block_byte_count_mismatch",
        "lifecycle_observed_byte_mismatch",
        "lease_observed_byte_mismatch",
        "transfer_observed_byte_mismatch",
        "observed_byte_count_exceeds_declared",
        "transfer_payload_exceeds_allocation",
    }
    gates = {
        "canonical_fields": not bool(issue_codes & canonical_codes),
        "event_semantics": not bool(
            issue_codes
            & {
                "unknown_action",
                "invalid_sequenced_status",
                "invalid_atomic_status",
                "action_block_cardinality",
                "invalid_allocation_capacity",
                "nonzero_logical_resource",
                "invalid_transfer_resource",
                "missing_action_parent",
                "unexpected_action_parent",
                "unexpected_action_metadata",
            }
        ),
        "event_ids_unique": "duplicate_event_id" not in issue_codes,
        "block_identity": not bool(
            issue_codes
            & {
                "block_identity_count_mismatch",
                "duplicate_block_ref_in_event",
                "block_byte_count_mismatch",
            }
        ),
        "physical_allocation_conservation": not bool(issue_codes & physical_codes),
        "content_mapping_conservation": not bool(issue_codes & mapping_codes),
        "owner_binding_conservation": not bool(issue_codes & binding_codes),
        "lease_terminal_conservation": not bool(issue_codes & lease_codes),
        "transfer_terminal_conservation": not bool(issue_codes & transfer_codes),
        "lifecycle_ordering": not bool(issue_codes & ordering_issue_codes),
        "byte_conservation": not bool(issue_codes & byte_codes),
        "required_action_coverage": not missing_actions,
    }
    gates["passed"] = (
        bool(materialized)
        and structurally_valid_rows == len(materialized)
        and issue_dict["total"] == 0
        and all(gates.values())
    )

    transfer_balance = {}
    for action in sorted(TRANSFER_ACTIONS):
        action_totals = totals[action]
        scheduled = int(action_totals.get("scheduled_events", 0))
        completed = int(action_totals.get("completed_events", 0))
        failed = int(action_totals.get("failed_events", 0))
        cancelled = int(action_totals.get("cancelled_events", 0))
        terminal = completed + failed + cancelled
        transfer_balance[action] = {
            "scheduled_operations": scheduled,
            "completed_operations": completed,
            "failed_operations": failed,
            "cancelled_operations": cancelled,
            "inflight_operations": max(0, scheduled - terminal),
            "terminal_exceeds_scheduled": terminal > scheduled,
        }

    allocation_open_keys = set(allocation_opens)
    evicted_keys = set(allocation_evicts)
    lease_statuses = Counter(
        str(row["status"])
        for rows_for_lease in lease_operations.values()
        for _, row in rows_for_lease
        if row["status"] in TRANSFER_TERMINAL_STATUSES
    )
    return {
        "schema_version": "kv_lifecycle_accounting_report_v2",
        "source": source,
        "rows": len(materialized),
        "structurally_valid_rows": structurally_valid_rows,
        "observed_actions": dict(sorted(actions.items())),
        "observed_statuses": dict(sorted(statuses.items())),
        "required_actions": list(required),
        "missing_actions": missing_actions,
        "totals": {
            action: dict(sorted(counter.items()))
            for action, counter in sorted(totals.items())
        },
        "physical_allocations": {
            "allocated": len(allocation_open_keys),
            "evicted": len(evicted_keys),
            "live": len(allocation_open_keys - evicted_keys),
            "allocated_bytes": sum(
                int(entries[0][1]["byte_count"])
                for entries in allocation_opens.values()
                if entries
            ),
            "evicted_bytes": sum(
                int(entries[0][1]["byte_count"])
                for entries in allocation_evicts.values()
                if entries
            ),
        },
        "content_mappings": {
            "opened": len(mapping_opens),
            "unmapped": len(mapping_closes),
            "live": len(set(mapping_opens) - set(mapping_closes)),
        },
        "owner_bindings": {
            "opened": len(binding_opens),
            "released": len(binding_releases),
            "live": len(set(binding_opens) - set(binding_releases)),
        },
        "leases": {
            "opened": sum(
                1
                for lease_rows in lease_operations.values()
                if any(row["status"] == "scheduled" for _, row in lease_rows)
            ),
            "completed": lease_statuses["completed"],
            "failed": lease_statuses["failed"],
            "cancelled": lease_statuses["cancelled"],
            "live": sum(
                1
                for lease_rows in lease_operations.values()
                if any(row["status"] == "scheduled" for _, row in lease_rows)
                and not any(
                    row["status"] in TRANSFER_TERMINAL_STATUSES for _, row in lease_rows
                )
            ),
        },
        "transfer_operations": len(operations),
        "transfer_balance": transfer_balance,
        "payload_bytes": payload_bytes,
        "gates": gates,
        "issues": issue_dict,
    }


def audit_jsonl(
    path: Path,
    *,
    required_actions: Sequence[str] = REQUIRED_ACTIONS,
) -> dict[str, Any]:
    """Audit one JSONL trace, isolating canonical rows when formats coexist.

    Runtime traces may retain diagnostic legacy rows during the schema
    transition.  Once a trace contains canonical lifecycle events, those rows
    form the accounting ledger and legacy rows are reported but excluded.  A
    purely legacy trace is still audited verbatim so it cannot pass by being
    silently interpreted as an empty canonical ledger.
    """

    source_rows = read_jsonl(path)
    canonical_rows = [
        row
        for row in source_rows
        if row.get("schema_version") == CANONICAL_EVENT_SCHEMA
    ]
    audit_rows = canonical_rows if canonical_rows else source_rows
    report = audit_events(
        audit_rows,
        required_actions=required_actions,
        source=str(path.resolve()),
    )
    report["source_rows"] = len(source_rows)
    report["canonical_rows"] = len(canonical_rows)
    report["ignored_noncanonical_rows"] = (
        len(source_rows) - len(canonical_rows) if canonical_rows else 0
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument(
        "--required-actions",
        default=",".join(REQUIRED_ACTIONS),
        help="Comma-separated lifecycle actions required in this audit scope.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    required_actions = tuple(
        item.strip() for item in args.required_actions.split(",") if item.strip()
    )
    report = audit_jsonl(args.trace, required_actions=required_actions)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
        return
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
