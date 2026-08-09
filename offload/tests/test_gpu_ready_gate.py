from offload.runtime.execution_table import ExecutionBlockTable
from offload.core.identity import CacheBlockKey, DeviceType, ExecutionBlockRef, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.metrics_v34 import V34Metrics
from offload.runtime.ready_gate import GPUReadyGate
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.transfer_task import TransferStatus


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


def ref(index=0):
    return ExecutionBlockRef("seq", index, "req")


def seeded_cpu_only_table(execution_table=None, metrics=None):
    table = StaticResidencyTable(execution_table=execution_table, metrics=metrics)
    table.put_gpu_bundle(bundle(), gpu_replica())
    d2h = table.start_d2h(intent_id="d2h", cache_block_key=key(), expected_block_policy_version=1, now_mono=1.0)
    table.complete_d2h(d2h.task_id)
    table.drop_gpu_copy(key())
    return table


def test_gpu_ready_published_only_after_execution_table_commit():
    execution_table = ExecutionBlockTable()
    table = seeded_cpu_only_table(execution_table=execution_table)
    gate = GPUReadyGate(table, execution_table=execution_table)
    block_ref = ref()

    before = gate.evaluate([key()], execution_refs_by_block={key(): [block_ref]})
    assert not before.runnable
    assert before.missing_gpu_ready == (key(),)

    h2d = table.start_h2d(
        intent_id="h2d",
        cache_block_key=key(),
        expected_block_policy_version=2,
        now_mono=2.0,
        execution_block_refs=[block_ref],
    )
    copying = gate.evaluate([key()], execution_refs_by_block={key(): [block_ref]})
    assert not copying.runnable

    done = table.complete_h2d(h2d.task_id)
    after = gate.evaluate([key()], execution_refs_by_block={key(): [block_ref]})

    assert done.status == TransferStatus.COMPLETED
    assert after.runnable
    assert table.get(key()).execution_mapping_ready
    assert execution_table.is_ready(block_ref, key(), table.get(key()).gpu_replica)


def test_execution_table_commit_failure_keeps_request_not_runnable():
    execution_table = ExecutionBlockTable()
    table = seeded_cpu_only_table(execution_table=execution_table)
    gate = GPUReadyGate(table, execution_table=execution_table)
    block_ref = ref()
    h2d = table.start_h2d(
        intent_id="h2d",
        cache_block_key=key(),
        expected_block_policy_version=2,
        now_mono=2.0,
        execution_block_refs=[block_ref],
    )
    execution_table.fail_next_commit = True

    done = table.complete_h2d(h2d.task_id)
    result = gate.evaluate([key()], execution_refs_by_block={key(): [block_ref]})

    assert done.status == TransferStatus.FAILED
    assert table.get(key()).state == ResidencyState.CPU_ONLY
    assert not table.get(key()).execution_mapping_ready
    assert not result.runnable
    assert execution_table.mapping_for(block_ref) is None


def test_ready_gate_counts_request_before_ready_metric():
    metrics = V34Metrics()
    table = seeded_cpu_only_table(metrics=metrics)
    gate = GPUReadyGate(table, metrics=metrics)

    result = gate.evaluate([key()])

    assert not result.runnable
    assert metrics.request_before_ready_count == 1
