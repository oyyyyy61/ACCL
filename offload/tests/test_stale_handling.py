
from offload.core.action_intent import ActionIntent, ActionPriority
from offload.core.identity import CacheBlockKey, DeviceType, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion


def key(name="h1"):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def layout():
    return KVLayoutDescriptor("commit", "model", "tok", "attn", 16, "fp16", 2, 1, 4, "shape", "stride", 11)


def regions(kind):
    return [TensorRegion(0, kind, 0, 4), TensorRegion(1, kind, 4, 4)]


def bundle(payload=b"hello-world"):
    return KVBlockBundle(key(), layout(), 16, True, 1, k_tensor_regions_by_layer=regions("K"), v_tensor_regions_by_layer=regions("V"), total_bytes=len(payload), payload=payload)


def gpu_replica(generation=1):
    return ReplicaHandle(DeviceType.GPU, 0, "gpu-source", generation)


def intent(intent_id, action, cache_key=None, version=1):
    return ActionIntent(intent_id, intent_id, 1, action, cache_key or key(), version, 1, 1, ActionPriority.L2_D2H, None, "test", 1.0, 31.0)

from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.transfer_task import TransferStatus


def seeded_table():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    return table


def test_policy_stale_d2h_keeps_valid_duplicate():
    table = seeded_table()
    task = table.start_d2h(intent_id="i1", cache_block_key=key(), expected_block_policy_version=1, now_mono=1.0)
    done = table.complete_d2h(task.task_id, current_block_policy_version=2)
    record = table.get(key())

    assert done.status == TransferStatus.POLICY_STALE
    assert record.state == ResidencyState.GPU_AND_CPU
    assert record.gpu_copy_valid
    assert record.cpu_copy_valid


def test_data_stale_d2h_discards_target_copy_and_returns_gpu_only():
    table = seeded_table()
    task = table.start_d2h(intent_id="i1", cache_block_key=key(), expected_block_policy_version=1, now_mono=1.0)
    table.get(key()).content_version += 1
    done = table.complete_d2h(task.task_id)
    record = table.get(key())

    assert done.status == TransferStatus.DATA_STALE
    assert record.state == ResidencyState.GPU_ONLY
    assert not record.cpu_copy_valid


def test_allocation_stale_d2h_does_not_update_new_replica():
    table = seeded_table()
    task = table.start_d2h(intent_id="i1", cache_block_key=key(), expected_block_policy_version=1, now_mono=1.0)
    table.get(key()).gpu_replica = gpu_replica(generation=2)
    done = table.complete_d2h(task.task_id)
    record = table.get(key())

    assert done.status == TransferStatus.ALLOCATION_STALE
    assert record.state == ResidencyState.GPU_ONLY
    assert not record.cpu_copy_valid
    assert record.gpu_replica == gpu_replica(generation=2)
