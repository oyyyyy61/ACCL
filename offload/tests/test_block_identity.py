import pytest

from offload.core.identity import (
    CacheBlockKey,
    DeviceType,
    ExecutionBlockRef,
    KVLayoutDescriptor,
    ReplicaHandle,
)


def key(block_hash="h1", parent="p0", dtype="fp16", salt=None):
    return CacheBlockKey(
        block_hash=block_hash,
        parent_block_hash=parent,
        model_fingerprint="model-a",
        tokenizer_fingerprint="tok-a",
        lora_or_adapter_fingerprint=None,
        block_size=16,
        kv_dtype=dtype,
        prefix_cache_salt=salt,
    )


def test_cache_block_key_is_stable_content_identity_not_semantic_identity():
    first = key(block_hash="same-text", parent="parent-a")
    different_prefix = key(block_hash="same-text", parent="parent-b")
    different_dtype = key(block_hash="same-text", parent="parent-a", dtype="bf16")

    assert first == key(block_hash="same-text", parent="parent-a")
    assert first != different_prefix
    assert first != different_dtype
    assert len({first, different_prefix, different_dtype}) == 3


def test_execution_block_ref_is_request_local():
    a = ExecutionBlockRef(sequence_id="seq-1", logical_block_index=0, request_id="req-a")
    b = ExecutionBlockRef(sequence_id="seq-2", logical_block_index=0, request_id="req-b")

    assert a != b
    assert a.logical_block_index == b.logical_block_index


def test_replica_handle_generation_guards_physical_reuse():
    old = ReplicaHandle(DeviceType.GPU, 0, "gpu-block-7", 1)
    new = ReplicaHandle(DeviceType.GPU, 0, "gpu-block-7", 2)

    assert not old.same_allocation(new)
    assert old.physical_block_id == new.physical_block_id


def test_identity_validates_required_fields_and_layout_sizes():
    with pytest.raises(ValueError):
        key(block_hash="")
    with pytest.raises(ValueError):
        ExecutionBlockRef(sequence_id="seq", logical_block_index=-1, request_id="req")
    with pytest.raises(ValueError):
        KVLayoutDescriptor(
            target_vllm_commit="commit",
            model_id="model",
            tokenizer_id="tok",
            attention_backend="attn",
            block_size=0,
            kv_cache_dtype="fp16",
            num_layers=1,
            num_kv_heads=1,
            head_size=128,
            per_layer_shape="shape",
            per_layer_stride="stride",
            bytes_per_block=1,
        )
