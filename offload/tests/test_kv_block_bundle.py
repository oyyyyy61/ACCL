
from offload.core.action_intent import ActionIntent, ActionPriority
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

import pytest


def test_bundle_requires_complete_kv_regions_for_transfer():
    item = bundle()

    assert item.has_complete_layer_regions
    item.require_transferable()


def test_missing_layer_region_is_not_transferable():
    item = KVBlockBundle(
        key(),
        layout(),
        16,
        True,
        1,
        k_tensor_regions_by_layer=[TensorRegion(0, "K", 0, 4)],
        v_tensor_regions_by_layer=regions("V"),
        total_bytes=3,
        payload=b"abc",
    )

    assert not item.has_complete_layer_regions
    with pytest.raises(RuntimeError):
        item.require_transferable()


def test_unsealed_bundle_is_not_transferable():
    item = bundle()
    item.sealed = False

    with pytest.raises(RuntimeError):
        item.require_transferable()
