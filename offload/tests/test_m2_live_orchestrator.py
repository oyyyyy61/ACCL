import copy

import pytest
import torch
from transformers import DynamicCache

from offload.benchmarks import m2_live_orchestrator
from offload.benchmarks.m2_live_orchestrator import (
    CacheTensorSpec,
    _canonical_json,
    _sha256_bytes,
    _validate_protocol,
    restore_dynamic_cache,
    serialize_dynamic_cache,
)


def test_dynamic_cache_byte_roundtrip_is_exact_on_cpu():
    layers = []
    for layer_index in range(3):
        key = torch.arange(24, dtype=torch.bfloat16).reshape(1, 2, 3, 4)
        value = (key + layer_index + 1).contiguous()
        layers.append((key + layer_index, value, None))
    original = DynamicCache(ddp_cache_data=layers)

    payload, specs, k_regions, v_regions = serialize_dynamic_cache(original)
    restored = restore_dynamic_cache(payload, specs, device="cpu")

    assert len(k_regions) == 3
    assert len(v_regions) == 3
    assert all(isinstance(spec, CacheTensorSpec) for spec in specs)
    for expected, observed in zip(original, restored, strict=True):
        assert torch.equal(expected[0], observed[0])
        assert torch.equal(expected[1], observed[1])


def test_protocol_validation_uses_provenance_passed_field(monkeypatch):
    protocol = {
        "schema_version": m2_live_orchestrator.SCHEMA_VERSION,
        "configuration": {},
        "provenance": {"records": {}},
    }
    protocol["protocol_sha256"] = _sha256_bytes(_canonical_json(protocol))
    monkeypatch.setattr(
        m2_live_orchestrator,
        "verify_provenance",
        lambda _: {"passed": True},
    )
    _validate_protocol(protocol)

    rejected = copy.deepcopy(protocol)
    monkeypatch.setattr(
        m2_live_orchestrator,
        "verify_provenance",
        lambda _: {"passed": False, "checks": {"runner": {"matched": False}}},
    )
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        _validate_protocol(rejected)
