from offload.core.action_intent import ActionCompletionStatus, ActionIntent, ActionPriority, ActionType
from offload.core.identity import CacheBlockKey, DeviceType, ExecutionBlockRef, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.metrics_v34 import V34Metrics
from offload.runtime.replay_log import ReplayLog
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.runtime_events import RuntimeEventType, RuntimeExceptionHandler
from offload.core.segment_binding import SegmentBinding
from offload.core.ttl_lease import LeaseReason, TTLLease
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


def intent(intent_id="i1"):
    return ActionIntent(intent_id, intent_id, 1, ActionType.OFFLOAD_D2H, key(), 1, 1, 1, ActionPriority.L2_D2H, None, "test", 1.0, 31.0)


def binding():
    ref = ExecutionBlockRef("seq", 0, "req")
    return SegmentBinding("bind", "seg", "semantic", "req", "program", "workflow", 1, [ref], [key()], created_at_mono=1.0)


def lease():
    return TTLLease("lease", "req", "bind", [key()], "workflow", 1, 1, 1.0, 10.0, LeaseReason.TOOL_WAIT)


def test_exception_handler_closes_binding_invalidates_lease_and_logs_event():
    log = ReplayLog()
    item = binding()
    protection = lease()
    handler = RuntimeExceptionHandler(replay_log=log)

    result = handler.handle(RuntimeEventType.REQUEST_CANCELLED, now_mono=4.0, bindings=[item], leases=[protection])

    assert result.closed_binding_ids == ("bind",)
    assert result.invalidated_lease_ids == ("lease",)
    assert not item.is_active
    assert not protection.valid
    assert log.by_type("runtime_exception")[0].payload["event_type"] == "request_cancelled"


def test_copy_failed_rolls_back_inflight_transfer_and_records_completion():
    log = ReplayLog()
    metrics = V34Metrics()
    table = StaticResidencyTable(replay_log=log, metrics=metrics)
    table.put_gpu_bundle(bundle(), gpu_replica())
    adapter = V34RuntimeAdapter(table, replay_log=log)
    adapter.submit(intent(), now_mono=1.0)
    handler = RuntimeExceptionHandler(adapter=adapter, replay_log=log, metrics=metrics)

    result = handler.handle(RuntimeEventType.COPY_FAILED, now_mono=2.0, fail_intent_ids=["i1"])
    completion = adapter._completions["i1"]

    assert result.failed_intent_ids == ("i1",)
    assert completion.status == ActionCompletionStatus.FAILED
    assert table.get(key()).state == ResidencyState.GPU_ONLY
    assert log.by_type("action_completion")[-1].payload["status"] == "FAILED"
