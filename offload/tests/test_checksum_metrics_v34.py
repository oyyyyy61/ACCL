from offload.core.identity import CacheBlockKey, DeviceType, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.metrics_v34 import V34Metrics
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.transfer_task import TransferStatus


def key():
    return CacheBlockKey("h1", None, "model", "tok", None, 16, "fp16")


def layout():
    return KVLayoutDescriptor("commit", "model", "tok", "attn", 16, "fp16", 2, 1, 4, "shape", "stride", 11)


def regions(kind):
    return [TensorRegion(0, kind, 0, 4), TensorRegion(1, kind, 4, 4)]


def bundle():
    payload = b"hello-world"
    return KVBlockBundle(key(), layout(), 16, True, 1, k_tensor_regions_by_layer=regions("K"), v_tensor_regions_by_layer=regions("V"), total_bytes=len(payload), payload=payload)


def gpu_replica():
    return ReplicaHandle(DeviceType.GPU, 0, "gpu-source", 1)


def test_d2h_checksum_mismatch_is_counted_and_rolls_back_target_copy():
    metrics = V34Metrics()
    table = StaticResidencyTable(metrics=metrics)
    table.put_gpu_bundle(bundle(), gpu_replica())
    task = table.start_d2h(intent_id="i1", cache_block_key=key(), expected_block_policy_version=1, now_mono=1.0)

    done = table.complete_d2h(task.task_id, copied_payload=b"corrupt")
    record = table.get(key())

    assert done.status == TransferStatus.DATA_STALE
    assert record.state == ResidencyState.GPU_ONLY
    assert not record.cpu_copy_valid
    assert metrics.kv_checksum_mismatch_count == 1
    assert metrics.stale_event_applied_count == 1
