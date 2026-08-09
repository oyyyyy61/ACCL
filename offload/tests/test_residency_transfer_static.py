from offload.core.identity import CacheBlockKey, DeviceType, KVLayoutDescriptor, ReplicaHandle
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.transfer_task import TransferStatus


def key():
    return CacheBlockKey("h1", None, "model", "tok", None, 16, "fp16")


def layout():
    return KVLayoutDescriptor(
        target_vllm_commit="commit",
        model_id="model",
        tokenizer_id="tok",
        attention_backend="attn",
        block_size=16,
        kv_cache_dtype="fp16",
        num_layers=2,
        num_kv_heads=1,
        head_size=4,
        per_layer_shape="[2, 16, 1, 4]",
        per_layer_stride="contiguous",
        bytes_per_block=11,
    )


def regions(kind):
    return [TensorRegion(0, kind, 0, 4), TensorRegion(1, kind, 4, 4)]


def bundle(payload=b"hello-world"):
    return KVBlockBundle(
        cache_block_key=key(),
        layout=layout(),
        valid_token_count=16,
        sealed=True,
        content_version=1,
        k_tensor_regions_by_layer=regions("K"),
        v_tensor_regions_by_layer=regions("V"),
        total_bytes=len(payload),
        payload=payload,
    )


def gpu_replica(generation=1):
    return ReplicaHandle(DeviceType.GPU, 0, "gpu-source", generation)


def test_static_d2h_h2d_roundtrip_preserves_checksum_and_ready_gate():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())

    d2h = table.start_d2h(
        intent_id="intent-d2h",
        cache_block_key=key(),
        expected_block_policy_version=1,
        now_mono=1.0,
    )
    completed_d2h = table.complete_d2h(d2h.task_id)
    record = table.get(key())

    assert completed_d2h.status == TransferStatus.COMPLETED
    assert completed_d2h.checksum_before == completed_d2h.checksum_after
    assert record.state == ResidencyState.GPU_AND_CPU
    assert record.cpu_copy_valid

    table.drop_gpu_copy(key())
    assert table.get(key()).state == ResidencyState.CPU_ONLY

    h2d = table.start_h2d(
        intent_id="intent-h2d",
        cache_block_key=key(),
        expected_block_policy_version=2,
        now_mono=2.0,
    )
    assert not table.get(key()).execution_mapping_ready
    completed_h2d = table.complete_h2d(h2d.task_id)

    assert completed_h2d.status == TransferStatus.COMPLETED
    assert completed_h2d.checksum_before == completed_h2d.checksum_after
    assert table.get(key()).execution_mapping_ready
    assert table.get(key()).state == ResidencyState.GPU_AND_CPU


def test_h2d_commit_failure_keeps_request_not_ready():
    table = StaticResidencyTable()
    table.put_gpu_bundle(bundle(), gpu_replica())
    d2h = table.start_d2h(
        intent_id="intent-d2h",
        cache_block_key=key(),
        expected_block_policy_version=1,
        now_mono=1.0,
    )
    table.complete_d2h(d2h.task_id)
    table.drop_gpu_copy(key())
    h2d = table.start_h2d(
        intent_id="intent-h2d",
        cache_block_key=key(),
        expected_block_policy_version=2,
        now_mono=2.0,
    )

    failed = table.complete_h2d(h2d.task_id, commit_execution_mapping=False)
    record = table.get(key())

    assert failed.status == TransferStatus.FAILED
    assert record.state == ResidencyState.CPU_ONLY
    assert not record.execution_mapping_ready


def test_allocation_stale_completion_does_not_update_residency():
    table = StaticResidencyTable()
    record = table.put_gpu_bundle(bundle(), gpu_replica())
    d2h = table.start_d2h(
        intent_id="intent-d2h",
        cache_block_key=key(),
        expected_block_policy_version=1,
        now_mono=1.0,
    )
    record.gpu_replica = gpu_replica(generation=2)

    stale = table.complete_d2h(d2h.task_id)

    assert stale.status == TransferStatus.ALLOCATION_STALE
    assert table.get(key()).state == ResidencyState.GPU_ONLY
    assert not table.get(key()).cpu_copy_valid
