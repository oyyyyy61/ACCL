from offload.core.action_intent import ActionIntent, ActionPriority, ActionType
from offload.core.identity import CacheBlockKey, DeviceType, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.replay_log import ReplayLog
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.v34_runtime_adapter import V34RuntimeAdapter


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


def intent():
    return ActionIntent("i1", "i1", 1, ActionType.OFFLOAD_D2H, key(), 1, 1, 1, ActionPriority.L2_D2H, None, "test", 1.0, 31.0)


def test_replay_log_records_ack_copy_and_completion_events():
    log = ReplayLog()
    table = StaticResidencyTable(replay_log=log)
    table.put_gpu_bundle(bundle(), gpu_replica())
    adapter = V34RuntimeAdapter(table, replay_log=log)

    adapter.submit(intent(), now_mono=1.0)
    adapter.complete("i1", now_mono=2.0)

    event_types = [event.event_type for event in log.events()]
    assert "action_ack" in event_types
    assert "copy_started" in event_types
    assert "copy_completed" in event_types
    assert "action_completion" in event_types
    assert log.by_type("action_completion")[0].payload["status"] == "COMPLETED"
