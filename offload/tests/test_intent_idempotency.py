
from offload.core.action_intent import ActionIntent, ActionPriority, ActionType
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

from offload.core.action_intent import ActionAckStatus, ActionCompletionStatus, ActionType
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.v34_runtime_adapter import V34RuntimeAdapter


def test_duplicate_intent_returns_duplicate_ack_without_new_task():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    adapter = V34RuntimeAdapter(table)
    request = intent("intent-1", ActionType.OFFLOAD_D2H)

    first = adapter.submit(request, now_mono=1.0)
    second = adapter.submit(request, now_mono=1.0)

    assert first.status == ActionAckStatus.ACCEPTED
    assert second.status == ActionAckStatus.DUPLICATE
    assert second.previous_result == ActionAckStatus.ACCEPTED.value
    assert len(adapter._tasks_by_intent) == 1


def test_duplicate_completion_returns_same_summary():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    adapter = V34RuntimeAdapter(table)
    request = intent("intent-1", ActionType.OFFLOAD_D2H)
    adapter.submit(request, now_mono=1.0)

    first = adapter.complete("intent-1")
    second = adapter.complete("intent-1")

    assert first == second
    assert first.status == ActionCompletionStatus.COMPLETED
