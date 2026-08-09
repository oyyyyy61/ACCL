import os
from pathlib import Path

import pytest

from offload.integrations.vllm_compat import (
    prefer_built_vllm_source,
    reset_prefix_cache,
    validate_vllm_api_profile,
)


def test_prefer_built_vllm_source_points_to_agentrix_checkout():
    repository_root = Path(__file__).resolve().parents[2]
    expected = Path(
        os.environ.get("ACCL_VLLM_ROOT", repository_root / "third_party/vllm")
    ).expanduser().resolve()
    extension = expected / "vllm" / "_C_stable_libtorch.abi3.so"
    if not extension.is_file():
        pytest.skip(f"compiled vendored vLLM extension is unavailable: {extension}")

    selected = prefer_built_vllm_source()

    assert selected == expected
    assert extension.exists()


def test_reset_prefix_cache_adapts_current_and_v010_signatures():
    class CurrentRuntime:
        def __init__(self):
            self.reset_connector = None

        def reset_prefix_cache(self, *, reset_connector=False):
            self.reset_connector = reset_connector

    class V010Runtime:
        def __init__(self):
            self.called = False

        def reset_prefix_cache(self):
            self.called = True

    current = CurrentRuntime()
    v010 = V010Runtime()

    reset_prefix_cache(current, reset_connector=True)
    reset_prefix_cache(v010, reset_connector=True)

    assert current.reset_connector is True
    assert v010.called


def test_validate_vllm_010_profile_rejects_other_versions():
    validate_vllm_api_profile("v0.10", "0.10.2")

    with pytest.raises(RuntimeError, match="requires vLLM 0.10.x"):
        validate_vllm_api_profile("v0.10", "0.22.0")
