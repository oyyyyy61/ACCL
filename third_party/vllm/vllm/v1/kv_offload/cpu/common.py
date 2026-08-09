# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from typing import Any

from typing_extensions import override

from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    OffloadAllocationRecord,
    OffloadingEvent,
    ReqContextSnapshot,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.lifecycle import (
    LifecycleBlockRef,
    LifecycleIdentity,
    append_lifecycle_event,
)


class CPUOffloadingMetrics:
    STORES_SKIPPED = "vllm:kv_offload_stores_skipped"
    CPU_CACHE_USAGE_PERC = "vllm:kv_offload_cpu_cache_usage_perc"
    CPU_CACHE_OCCUPANCY_PERC = "vllm:kv_offload_cpu_cache_occupancy_perc"


class CPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """
    Spec for loading/storing a KV block to CPU memory.
    """

    def __init__(
        self,
        block_ids: list[int],
        allocation_records: Sequence[OffloadAllocationRecord] = (),
    ):
        records = tuple(allocation_records)
        if len(records) not in (0, len(block_ids)):
            raise ValueError(
                "allocation_records must be empty or match the number of block_ids"
            )
        super().__init__(block_ids)
        self._allocation_records = records

    @property
    def allocation_records(self) -> tuple[OffloadAllocationRecord, ...]:
        return self._allocation_records

    @staticmethod
    @override
    def medium() -> str:
        return "CPU"


def cpu_lifecycle_identity(owner: ReqContextSnapshot) -> LifecycleIdentity:
    """Return the complete canonical identity captured for a CPU owner."""

    fields = {
        "trace_file": owner.trace_file,
        "trace_id": owner.trace_id,
        "run_id": owner.run_id,
        "phase": owner.phase,
        "workflow_id": owner.workflow_id,
        "request_id": owner.req_id,
    }
    for name, value in fields.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"strict CPU lifecycle owner requires non-empty {name}")
    return LifecycleIdentity(**fields)  # type: ignore[arg-type]


def _strict_cpu_allocation(
    record: OffloadAllocationRecord,
) -> tuple[LifecycleIdentity, LifecycleBlockRef, LifecycleBlockRef] | None:
    canonical_fields = (
        record.content_handle,
        record.allocate_event_id,
        record.mapping_id,
        record.map_event_id,
        record.request_binding_id,
        record.request_bind_event_id,
    )
    if not record.producer.lifecycle_accounting:
        if any(value is not None for value in canonical_fields):
            raise ValueError("legacy CPU allocation cannot carry canonical event IDs")
        return None

    identity = cpu_lifecycle_identity(record.producer)
    group_idx = get_offload_group_idx(record.key)
    if type(record.group_idx) is not int or record.group_idx != group_idx:
        raise ValueError("strict CPU allocation group does not match key")
    if type(record.physical_slot) is not int or record.physical_slot < 0:
        raise ValueError("strict CPU allocation physical_slot must be non-negative")
    if (
        type(record.allocation_generation) is not int
        or record.allocation_generation <= 0
    ):
        raise ValueError("strict CPU allocation generation must be positive")
    if type(record.payload_bytes) is not int or record.payload_bytes <= 0:
        raise ValueError("strict CPU allocation payload_bytes must be positive")
    if type(record.allocated_bytes) is not int or record.allocated_bytes <= 0:
        raise ValueError("strict CPU allocation allocated_bytes must be positive")
    if record.payload_bytes > record.allocated_bytes:
        raise ValueError("strict CPU allocation payload exceeds allocated capacity")

    expected_handle = bytes(record.key).hex()
    if record.content_handle != expected_handle:
        raise ValueError("strict CPU allocation content_handle does not match key")
    for name, value in {
        "allocate_event_id": record.allocate_event_id,
        "mapping_id": record.mapping_id,
        "map_event_id": record.map_event_id,
        "request_binding_id": record.request_binding_id,
        "request_bind_event_id": record.request_bind_event_id,
    }.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"strict CPU allocation requires non-empty {name}")

    capacity_ref = LifecycleBlockRef(
        block_id=f"cpu:{record.physical_slot}",
        identity_kind="physical_slot",
        allocation_generation=record.allocation_generation,
        byte_count=record.allocated_bytes,
    )
    reference_ref = LifecycleBlockRef(
        block_id=capacity_ref.block_id,
        identity_kind="physical_slot",
        allocation_generation=capacity_ref.allocation_generation,
        byte_count=0,
    )
    return identity, capacity_ref, reference_ref


def _allocation_extra(record: OffloadAllocationRecord) -> dict[str, Any]:
    return {
        "content_block_id": bytes(record.key).hex(),
        "payload_bytes": record.payload_bytes,
        "allocated_bytes": record.allocated_bytes,
        "group_idx": record.group_idx,
    }


def _owner_extra(owner: ReqContextSnapshot | None) -> dict[str, Any] | None:
    if owner is None:
        return None
    return {
        "req_id": owner.req_id,
        "lifecycle_accounting": owner.lifecycle_accounting,
        "trace_file": owner.trace_file,
        "trace_id": owner.trace_id,
        "run_id": owner.run_id,
        "phase": owner.phase,
        "workflow_id": owner.workflow_id,
    }


def append_cpu_allocation_open_events(
    records: Sequence[OffloadAllocationRecord],
) -> None:
    """Open allocation, content mapping, and producer binding in order."""

    validated = [(record, _strict_cpu_allocation(record)) for record in records]
    for record, lifecycle in validated:
        if lifecycle is None:
            continue
        identity, capacity_ref, reference_ref = lifecycle
        assert record.allocate_event_id is not None
        assert record.mapping_id is not None
        assert record.map_event_id is not None
        assert record.content_handle is not None
        assert record.request_binding_id is not None
        assert record.request_bind_event_id is not None
        extra = _allocation_extra(record)
        append_lifecycle_event(
            identity,
            source="vllm.offloading.cpu_manager",
            action="allocate",
            status="completed",
            operation_id=f"{record.allocate_event_id}:operation",
            reason="store_prepare",
            source_tier="none",
            target_tier="cpu",
            blocks=(capacity_ref,),
            observed_byte_count=capacity_ref.byte_count,
            event_id=record.allocate_event_id,
            extra=extra,
        )
        append_lifecycle_event(
            identity,
            source="vllm.offloading.cpu_manager",
            action="map",
            status="completed",
            operation_id=f"{record.mapping_id}:map",
            reason="content_registered",
            source_tier="cpu",
            target_tier="cpu",
            blocks=(reference_ref,),
            parent_event_id=record.allocate_event_id,
            observed_byte_count=0,
            event_id=record.map_event_id,
            mapping_id=record.mapping_id,
            content_handle=record.content_handle,
            extra=extra,
        )
        append_lifecycle_event(
            identity,
            source="vllm.offloading.cpu_manager",
            action="bind",
            status="completed",
            operation_id=f"{record.request_binding_id}:bind",
            reason="producer_attach",
            source_tier="cpu",
            target_tier="cpu",
            blocks=(reference_ref,),
            parent_event_id=record.allocate_event_id,
            observed_byte_count=0,
            event_id=record.request_bind_event_id,
            binding_kind="request",
            binding_id=record.request_binding_id,
            extra=extra,
        )


def append_cpu_request_binding_open(
    record: OffloadAllocationRecord,
    owner: ReqContextSnapshot,
    *,
    binding_id: str,
    bind_event_id: str,
) -> None:
    """Attach one strict load owner to an existing CPU allocation."""

    lifecycle = _strict_cpu_allocation(record)
    if lifecycle is None:
        raise ValueError("strict CPU load cannot bind a legacy allocation")
    owner_identity = cpu_lifecycle_identity(owner)
    _, _, reference_ref = lifecycle
    assert record.allocate_event_id is not None
    append_lifecycle_event(
        owner_identity,
        source="vllm.offloading.cpu_manager",
        action="bind",
        status="completed",
        operation_id=f"{binding_id}:bind",
        reason="load_attach",
        source_tier="cpu",
        target_tier="cpu",
        blocks=(reference_ref,),
        parent_event_id=record.allocate_event_id,
        observed_byte_count=0,
        event_id=bind_event_id,
        binding_kind="request",
        binding_id=binding_id,
        extra=_allocation_extra(record),
    )


def append_cpu_request_binding_release(
    record: OffloadAllocationRecord,
    owner: ReqContextSnapshot,
    *,
    binding_id: str,
    bind_event_id: str,
    reason: str,
) -> None:
    """Close one strict request binding."""

    lifecycle = _strict_cpu_allocation(record)
    if lifecycle is None:
        raise ValueError("strict CPU request cannot release a legacy allocation")
    owner_identity = cpu_lifecycle_identity(owner)
    _, _, reference_ref = lifecycle
    append_lifecycle_event(
        owner_identity,
        source="vllm.offloading.cpu_manager",
        action="release",
        status="completed",
        operation_id=f"{binding_id}:release",
        reason=reason,
        source_tier="cpu",
        target_tier="cpu",
        blocks=(reference_ref,),
        parent_event_id=bind_event_id,
        observed_byte_count=0,
        event_id=f"{binding_id}:release:completed",
        binding_kind="request",
        binding_id=binding_id,
        extra=_allocation_extra(record),
    )


def append_cpu_allocation_removal_events(event: OffloadingEvent) -> None:
    """Close live producer state, mapping, and allocation before slot reuse."""

    if not event.removed or event.lifecycle_accounted:
        return
    validated = [
        (record, _strict_cpu_allocation(record)) for record in event.allocation_records
    ]
    strict_records = [item for item in validated if item[1] is not None]
    if not strict_records:
        return
    if event.medium.upper() != "CPU":
        raise ValueError("strict CPU allocation removal has non-CPU medium")
    if not isinstance(event.reason, str) or not event.reason:
        raise ValueError("strict CPU allocation removal requires a reason")
    if type(event.timestamp_ns) is not int or event.timestamp_ns < 0:
        raise ValueError("strict CPU allocation removal requires timestamp_ns")
    event_keys = set(event.keys)
    if len(event_keys) != len(event.keys):
        raise ValueError("strict CPU allocation removal contains duplicate keys")
    if any(record.key not in event_keys for record, _ in strict_records):
        raise ValueError("CPU allocation record is missing from removal event keys")

    trigger_owner = _owner_extra(event.trigger_owner)
    for record, lifecycle in strict_records:
        assert lifecycle is not None
        identity, capacity_ref, reference_ref = lifecycle
        assert record.allocate_event_id is not None
        assert record.mapping_id is not None
        assert record.map_event_id is not None
        assert record.content_handle is not None
        assert record.request_binding_id is not None
        assert record.request_bind_event_id is not None
        extra = _allocation_extra(record)
        if trigger_owner is not None:
            extra["trigger_owner"] = trigger_owner
        if not record.producer_binding_released:
            append_lifecycle_event(
                identity,
                source="vllm.offloading.cpu_manager",
                action="release",
                status="completed",
                operation_id=f"{record.request_binding_id}:release",
                reason=event.reason,
                source_tier="cpu",
                target_tier="cpu",
                blocks=(reference_ref,),
                parent_event_id=record.request_bind_event_id,
                observed_byte_count=0,
                timestamp_ns=event.timestamp_ns,
                event_id=f"{record.request_binding_id}:release:completed",
                binding_kind="request",
                binding_id=record.request_binding_id,
                extra=extra,
            )
        append_lifecycle_event(
            identity,
            source="vllm.offloading.cpu_manager",
            action="unmap",
            status="completed",
            operation_id=f"{record.mapping_id}:unmap",
            reason=event.reason,
            source_tier="cpu",
            target_tier="cpu",
            blocks=(reference_ref,),
            parent_event_id=record.map_event_id,
            observed_byte_count=0,
            timestamp_ns=event.timestamp_ns,
            event_id=f"{record.mapping_id}:unmap:completed",
            mapping_id=record.mapping_id,
            content_handle=record.content_handle,
            extra=extra,
        )
        append_lifecycle_event(
            identity,
            source="vllm.offloading.cpu_manager",
            action="evict",
            status="completed",
            operation_id=f"{record.allocate_event_id}:evict",
            reason=event.reason,
            source_tier="cpu",
            target_tier="none",
            blocks=(capacity_ref,),
            parent_event_id=record.allocate_event_id,
            observed_byte_count=capacity_ref.byte_count,
            timestamp_ns=event.timestamp_ns,
            event_id=f"{record.allocate_event_id}:evict:completed",
            extra=extra,
        )
