from offload.core.action_intent import ActionAckStatus, ActionIntent, ActionPriority, ActionType
from offload.core.identity import CacheBlockKey, DeviceType, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.v34_runtime_adapter import V34RuntimeAdapter


def key(name="h1"):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def layout():
    return KVLayoutDescriptor("commit", "model", "tok", "attn", 16, "fp16", 2, 1, 4, "shape", "stride", 11)


def regions(kind):
    return [TensorRegion(0, kind, 0, 4), TensorRegion(1, kind, 4, 4)]


def bundle(payload=b"hello-world"):
    return KVBlockBundle(key(), layout(), 16, True, 1, k_tensor_regions_by_layer=regions("K"), v_tensor_regions_by_layer=regions("V"), total_bytes=len(payload), payload=payload)


def gpu_replica():
    return ReplicaHandle(DeviceType.GPU, 0, "gpu-source", 1)


def intent(intent_id, idempotency_key="idem-1"):
    return ActionIntent(intent_id, idempotency_key, 1, ActionType.OFFLOAD_D2H, key(), 1, 1, 1, ActionPriority.L2_D2H, None, "test", 1.0, 31.0)


def test_action_intent_has_stable_effective_event_id():
    request = intent("i1")
    explicit = ActionIntent("i2", "idem-2", 1, ActionType.OFFLOAD_D2H, key(), 1, 1, 1, ActionPriority.L2_D2H, None, "test", 1.0, 31.0, event_id="evt-1")

    assert request.effective_event_id == "intent:i1:1"
    assert explicit.effective_event_id == "evt-1"


def test_same_idempotency_key_returns_duplicate_ack_without_new_transfer():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    adapter = V34RuntimeAdapter(table)

    first = adapter.submit(intent("i1"), now_mono=1.0)
    duplicate = adapter.submit(intent("i2"), now_mono=2.0)

    assert first.status == ActionAckStatus.ACCEPTED
    assert duplicate.status == ActionAckStatus.DUPLICATE
    assert duplicate.previous_result == ActionAckStatus.ACCEPTED.value
    assert len(adapter._tasks_by_intent) == 1
