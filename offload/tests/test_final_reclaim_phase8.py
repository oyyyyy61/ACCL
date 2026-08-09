from offload.core.identity import CacheBlockKey, DeviceType, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.reclaim import CleanupAction, DuplicateCleanupPlanner, ReclaimExecutor
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable


def key(name="h1"):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def layout():
    return KVLayoutDescriptor("commit", "model", "tok", "attn", 16, "fp16", 2, 1, 4, "shape", "stride", 11)


def regions(kind):
    return [TensorRegion(0, kind, 0, 4), TensorRegion(1, kind, 4, 4)]


def bundle(payload=b"hello-world"):
    return KVBlockBundle(key(), layout(), 16, True, 1, k_tensor_regions_by_layer=regions("K"), v_tensor_regions_by_layer=regions("V"), total_bytes=len(payload), payload=payload)


def gpu_replica(name="gpu-source"):
    return ReplicaHandle(DeviceType.GPU, 0, name, 1)


def cpu_only_table():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    task = table.start_d2h(intent_id="d2h", cache_block_key=key(), expected_block_policy_version=1, now_mono=1.0)
    table.complete_d2h(task.task_id)
    table.drop_gpu_copy(key())
    return table


def test_semantic_dead_final_reclaim_removes_all_kv_replicas():
    table = cpu_only_table()
    record = table.get(key())
    decision = DuplicateCleanupPlanner().decide(record, semantic_dead=True)

    ReclaimExecutor(table).apply_cleanup(key(), decision)

    assert decision.action == CleanupAction.FINAL_RECLAIM
    assert table.get(key()).state == ResidencyState.FREED
    assert not table.get(key()).gpu_copy_valid
    assert not table.get(key()).cpu_copy_valid


def test_cache_evictable_cpu_only_final_reclaim_under_combined_pressure():
    table = cpu_only_table()
    decision = DuplicateCleanupPlanner().decide(
        table.get(key()),
        cache_evictable=True,
        combined_capacity_pressure=True,
    )

    ReclaimExecutor(table).apply_cleanup(key(), decision)

    assert decision.action == CleanupAction.FINAL_RECLAIM
    assert table.get(key()).state == ResidencyState.FREED


def test_final_reclaim_can_rebuild_by_prefill_to_gpu_only():
    table = cpu_only_table()
    executor = ReclaimExecutor(table)
    executor.apply_cleanup(key(), DuplicateCleanupPlanner().decide(table.get(key()), semantic_dead=True))

    rebuilt = executor.rebuild_by_prefill(bundle(b"rebuilt"), gpu_replica("gpu-rebuilt"))

    assert rebuilt.state == ResidencyState.GPU_ONLY
    assert rebuilt.gpu_copy_valid
    assert rebuilt.execution_mapping_ready
    assert table.read_gpu_payload(gpu_replica("gpu-rebuilt")) == b"rebuilt"
