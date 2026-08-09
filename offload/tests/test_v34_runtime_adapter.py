from dataclasses import replace

from offload.core.action_intent import (
    ActionAckStatus,
    ActionCompletionStatus,
    ActionIntent,
    ActionPriority,
    ActionType,
)
from offload.core.identity import (
    CacheBlockKey,
    DeviceType,
    ExecutionBlockRef,
    KVLayoutDescriptor,
    ReplicaHandle,
)
from offload.runtime.execution_table import ExecutionBlockTable
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.v34_runtime_adapter import V34RuntimeAdapter


def key(name="h1"):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def layout():
    return KVLayoutDescriptor(
        "commit", "model", "tok", "attn", 16, "fp16", 2, 1, 4, "shape", "stride", 11
    )


def regions(kind):
    return [TensorRegion(0, kind, 0, 4), TensorRegion(1, kind, 4, 4)]


def bundle(payload=b"hello-world"):
    return KVBlockBundle(
        key(),
        layout(),
        16,
        True,
        1,
        k_tensor_regions_by_layer=regions("K"),
        v_tensor_regions_by_layer=regions("V"),
        total_bytes=len(payload),
        payload=payload,
    )


def gpu_replica(generation=1):
    return ReplicaHandle(DeviceType.GPU, 0, "gpu-source", generation)


def intent(intent_id, action, cache_key=None, version=1):
    return ActionIntent(
        intent_id,
        intent_id,
        1,
        action,
        cache_key or key(),
        version,
        1,
        1,
        ActionPriority.L2_D2H,
        None,
        "test",
        1.0,
        31.0,
    )


def test_action_intent_to_transfer_to_residency_roundtrip():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    adapter = V34RuntimeAdapter(table)
    offload = intent("offload-1", ActionType.OFFLOAD_D2H)

    ack = adapter.submit(offload, now_mono=1.0)
    completion = adapter.complete("offload-1")

    assert ack.status == ActionAckStatus.ACCEPTED
    assert completion.status == ActionCompletionStatus.COMPLETED
    assert table.get(key()).state == ResidencyState.GPU_AND_CPU

    drop = intent("drop-1", ActionType.DROP_GPU_COPY)
    drop_ack = adapter.submit(drop, now_mono=2.0)
    assert drop_ack.status == ActionAckStatus.ACCEPTED
    assert table.get(key()).state == ResidencyState.CPU_ONLY

    restore = intent("restore-1", ActionType.RESTORE_H2D, version=2)
    restore_ack = adapter.submit(restore, now_mono=3.0)
    restore_completion = adapter.complete("restore-1")

    assert restore_ack.status == ActionAckStatus.ACCEPTED
    assert restore_completion.status == ActionCompletionStatus.COMPLETED
    assert table.get(key()).state == ResidencyState.GPU_AND_CPU
    assert table.get(key()).execution_mapping_ready


def test_restore_requires_and_forwards_execution_refs_when_table_is_active():
    execution_table = ExecutionBlockTable()
    table = StaticResidencyTable(execution_table=execution_table)
    table.put_gpu_bundle(bundle(), gpu_replica())
    adapter = V34RuntimeAdapter(table)

    adapter.submit(intent("offload-refs", ActionType.OFFLOAD_D2H), now_mono=1.0)
    adapter.complete("offload-refs")
    table.drop_gpu_copy(key())
    missing = adapter.submit(
        intent("restore-missing", ActionType.RESTORE_H2D, version=2),
        now_mono=2.0,
    )
    assert missing.status == ActionAckStatus.REJECTED
    assert "execution_block_refs" in missing.reason

    ref = ExecutionBlockRef("sequence", 0, "request")
    restore = intent("restore-refs", ActionType.RESTORE_H2D, version=2)
    restore = replace(restore, execution_block_refs=(ref,))
    accepted = adapter.submit(restore, now_mono=3.0)
    completed = adapter.complete("restore-refs")

    assert accepted.status == ActionAckStatus.ACCEPTED
    assert completed.status == ActionCompletionStatus.COMPLETED
    assert execution_table.is_ready(ref, key(), table.get(key()).gpu_replica)
