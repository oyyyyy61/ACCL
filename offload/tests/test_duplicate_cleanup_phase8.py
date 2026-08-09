from offload.core.identity import CacheBlockKey, DeviceType, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.reclaim import CleanupAction, DuplicateCleanupPlanner, ReclaimExecutor
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable


def key():
    return CacheBlockKey("h1", None, "model", "tok", None, 16, "fp16")


def layout():
    return KVLayoutDescriptor("commit", "model", "tok", "attn", 16, "fp16", 2, 1, 4, "shape", "stride", 11)


def regions(kind):
    return [TensorRegion(0, kind, 0, 4), TensorRegion(1, kind, 4, 4)]


def bundle(payload=b"hello-world"):
    return KVBlockBundle(key(), layout(), 16, True, 1, k_tensor_regions_by_layer=regions("K"), v_tensor_regions_by_layer=regions("V"), total_bytes=len(payload), payload=payload)


def gpu_replica(name="gpu-source"):
    return ReplicaHandle(DeviceType.GPU, 0, name, 1)


def gpu_and_cpu_table():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    task = table.start_d2h(intent_id="d2h", cache_block_key=key(), expected_block_policy_version=1, now_mono=1.0)
    table.complete_d2h(task.task_id)
    return table


def test_duplicate_cleanup_drops_gpu_copy_without_final_reclaim():
    table = gpu_and_cpu_table()
    record = table.get(key())
    decision = DuplicateCleanupPlanner().decide(record, gpu_pressure_high=True)

    ReclaimExecutor(table).apply_cleanup(key(), decision)

    assert decision.action == CleanupAction.DROP_GPU_COPY
    assert table.get(key()).state == ResidencyState.CPU_ONLY
    assert table.get(key()).cpu_copy_valid
    assert not table.get(key()).gpu_copy_valid


def test_duplicate_cleanup_drops_cpu_copy_when_gpu_is_protected():
    table = gpu_and_cpu_table()
    record = table.get(key())
    decision = DuplicateCleanupPlanner().decide(record, cpu_pressure_high=True, gpu_protected=True)

    ReclaimExecutor(table).apply_cleanup(key(), decision)

    assert decision.action == CleanupAction.DROP_CPU_COPY
    assert table.get(key()).state == ResidencyState.GPU_ONLY
    assert table.get(key()).gpu_copy_valid
    assert not table.get(key()).cpu_copy_valid
