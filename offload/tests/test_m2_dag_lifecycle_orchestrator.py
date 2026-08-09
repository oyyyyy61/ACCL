import pytest

from offload.core.action_intent import ActionAckStatus, ActionType
from offload.core.identity import (
    CacheBlockKey,
    DeviceType,
    ExecutionBlockRef,
    KVLayoutDescriptor,
    ReplicaHandle,
)
from offload.core.policy_engine_v34 import PressureLevel, PressureSnapshot
from offload.core.segment_binding import (
    RetentionClass,
    ReuseScope,
    SegmentBinding,
    SegmentMeta,
    SourceType,
    TaskTier,
)
from offload.core.ttl_lease import LeaseReason, TTLLease
from offload.runtime.dag_lifecycle_orchestrator import DAGLifecycleOrchestrator
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.residency import ResidencyState


def cache_key() -> CacheBlockKey:
    return CacheBlockKey("shared", None, "model", "tok", None, 16, "fp16")


def layout() -> KVLayoutDescriptor:
    return KVLayoutDescriptor(
        "commit",
        "model",
        "tok",
        "attn",
        16,
        "fp16",
        2,
        1,
        4,
        "shape",
        "stride",
        11,
    )


def bundle(payload: bytes = b"hello-world") -> KVBlockBundle:
    regions_k = [TensorRegion(0, "K", 0, 4), TensorRegion(1, "K", 4, 4)]
    regions_v = [TensorRegion(0, "V", 0, 4), TensorRegion(1, "V", 4, 4)]
    return KVBlockBundle(
        cache_key(),
        layout(),
        16,
        True,
        1,
        k_tensor_regions_by_layer=regions_k,
        v_tensor_regions_by_layer=regions_v,
        total_bytes=len(payload),
        payload=payload,
    )


def segment(name: str, request_id: str) -> SegmentMeta:
    return SegmentMeta(
        segment_id=f"segment-{name}",
        semantic_segment_id="semantic-shared",
        program_id="program",
        workflow_id="workflow",
        workflow_epoch=1,
        request_id=request_id,
        node_id=f"node-{name}",
        source_type=SourceType.USER_INPUT,
        reuse_scope=ReuseScope.WORKFLOW_SHARED,
        token_range=(0, 16),
        task_tier=TaskTier.L2,
        tier_reason="test",
        retention_class=RetentionClass.CURRENT_WORKFLOW,
        next_use_lower_bound=100.0,
        next_use_estimate=110.0,
        next_use_confidence=0.9,
        policy_input_version=1,
    )


def binding(name: str, request_id: str) -> SegmentBinding:
    return SegmentBinding(
        binding_id=f"binding-{name}",
        segment_id=f"segment-{name}",
        semantic_segment_id="semantic-shared",
        request_id=request_id,
        program_id="program",
        workflow_id="workflow",
        workflow_epoch=1,
        execution_block_refs=[ExecutionBlockRef(f"sequence-{name}", 0, request_id)],
        cache_block_keys=[cache_key()],
        created_at_mono=1.0,
    )


def test_shared_block_lifecycle_closes_owner_transfer_mapping_and_reclaim():
    orchestrator = DAGLifecycleOrchestrator()
    first_segment = segment("a", "request-a")
    second_segment = segment("b", "request-b")
    first_binding = binding("a", "request-a")
    second_binding = binding("b", "request-b")

    orchestrator.register_segment(first_segment)
    orchestrator.register_segment(second_segment)
    orchestrator.register_binding(first_binding)
    orchestrator.register_binding(second_binding)
    orchestrator.register_gpu_bundle(
        bundle(),
        ReplicaHandle(DeviceType.GPU, 0, "gpu-source", 1),
        now_mono=1.0,
    )

    assert orchestrator.ready_for_binding(first_binding.binding_id).runnable
    assert orchestrator.ready_for_binding(second_binding.binding_id).runnable
    assert orchestrator.audit().passed

    orchestrator.mark_tool_waiting(first_binding.binding_id)
    orchestrator.mark_tool_waiting(second_binding.binding_id)
    orchestrator.add_lease(
        TTLLease(
            "lease-a",
            "request-a",
            first_binding.binding_id,
            [cache_key()],
            "workflow",
            1,
            1,
            1.0,
            20.0,
            LeaseReason.TOOL_WAIT,
        )
    )
    pressure = PressureSnapshot(gpu=PressureLevel.MID)
    assert orchestrator.plan_actions(cache_key(), now_mono=2.0, pressure=pressure) == ()

    assert orchestrator.invalidate_lease("lease-a", now_mono=3.0)
    assert not orchestrator.invalidate_lease("lease-a", now_mono=3.1)
    orchestrator.mark_retained_cache(first_binding.binding_id)
    orchestrator.mark_retained_cache(second_binding.binding_id)
    offload_actions = orchestrator.plan_actions(
        cache_key(),
        now_mono=4.0,
        pressure=pressure,
    )
    assert [intent.action for intent in offload_actions] == [ActionType.OFFLOAD_D2H]

    offload_ack = orchestrator.submit_action(offload_actions[0], now_mono=4.0)
    offload_completion = orchestrator.complete_action(
        offload_actions[0].intent_id,
        now_mono=4.1,
    )
    assert offload_ack.status == ActionAckStatus.ACCEPTED
    assert offload_completion.status.value == "COMPLETED"
    assert (
        orchestrator.residency_table.get(cache_key()).state
        == ResidencyState.GPU_AND_CPU
    )

    drop_ack = orchestrator.drop_gpu_copy(cache_key(), now_mono=4.2)
    assert drop_ack.status == ActionAckStatus.ACCEPTED
    assert (
        orchestrator.residency_table.get(cache_key()).state == ResidencyState.CPU_ONLY
    )
    assert not orchestrator.ready_for_binding(first_binding.binding_id).runnable
    assert not orchestrator.ready_for_binding(second_binding.binding_id).runnable
    assert orchestrator.audit().passed

    orchestrator.mark_required(first_binding.binding_id)
    orchestrator.mark_required(second_binding.binding_id)
    restore_actions = orchestrator.plan_actions(cache_key(), now_mono=5.0)
    assert [intent.action for intent in restore_actions] == [ActionType.RESTORE_H2D]
    assert set(restore_actions[0].execution_block_refs) == {
        first_binding.execution_block_refs[0],
        second_binding.execution_block_refs[0],
    }

    restore_ack = orchestrator.submit_action(restore_actions[0], now_mono=5.0)
    task = orchestrator.runtime_adapter.task_for_intent(restore_actions[0].intent_id)
    assert set(task.execution_block_refs) == set(
        restore_actions[0].execution_block_refs
    )
    restore_completion = orchestrator.complete_action(
        restore_actions[0].intent_id,
        now_mono=5.1,
    )
    assert restore_ack.status == ActionAckStatus.ACCEPTED
    assert restore_completion.status.value == "COMPLETED"
    record = orchestrator.residency_table.get(cache_key())
    assert record.gpu_replica is not None
    assert (
        orchestrator.residency_table.read_gpu_payload(record.gpu_replica)
        == b"hello-world"
    )
    assert orchestrator.ready_for_binding(first_binding.binding_id).runnable
    assert orchestrator.ready_for_binding(second_binding.binding_id).runnable

    first_release = orchestrator.release_binding(
        first_binding.binding_id,
        now_mono=6.0,
    )
    assert not first_release.already_closed
    assert first_release.remaining_active_bindings == 1
    assert first_release.unmapped_execution_refs == tuple(
        first_binding.execution_block_refs
    )
    assert orchestrator.ready_for_binding(second_binding.binding_id).runnable
    with pytest.raises(RuntimeError, match="active bindings"):
        orchestrator.final_reclaim(cache_key(), now_mono=6.1)

    duplicate_release = orchestrator.release_binding(
        first_binding.binding_id,
        now_mono=6.2,
    )
    assert duplicate_release.already_closed
    assert duplicate_release.remaining_active_bindings == 1

    second_release = orchestrator.release_binding(
        second_binding.binding_id,
        now_mono=7.0,
    )
    assert second_release.remaining_active_bindings == 0
    assert orchestrator.final_reclaim(cache_key(), now_mono=7.1)
    assert not orchestrator.final_reclaim(cache_key(), now_mono=7.2)
    assert orchestrator.residency_table.get(cache_key()).state == ResidencyState.FREED

    audit = orchestrator.audit()
    assert audit.passed
    assert audit.active_bindings == 0
    assert audit.active_leases == 0
    assert audit.execution_mappings == 0


def test_live_record_cannot_be_overwritten_or_reclaimed_with_mapping():
    orchestrator = DAGLifecycleOrchestrator()
    canonical_segment = segment("a", "request-a")
    canonical_binding = binding("a", "request-a")
    orchestrator.register_segment(canonical_segment)
    orchestrator.register_binding(canonical_binding)
    replica = ReplicaHandle(DeviceType.GPU, 0, "gpu-source", 1)
    orchestrator.register_gpu_bundle(bundle(), replica, now_mono=1.0)

    with pytest.raises(RuntimeError, match="overwrite a live"):
        orchestrator.residency_table.put_gpu_bundle(bundle(), replica)
    with pytest.raises(RuntimeError, match="execution mappings"):
        orchestrator.residency_table.final_reclaim(cache_key())
