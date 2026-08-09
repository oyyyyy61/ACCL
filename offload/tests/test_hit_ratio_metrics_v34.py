import pytest

from offload.runtime.metrics_v34 import HitRatioMetrics, V34Metrics


def test_three_level_hit_ratio_snapshot():
    metrics = HitRatioMetrics()

    metrics.record_required_block(gpu_ready=True)
    metrics.record_required_block(cpu_restored=True)
    metrics.record_required_block(prefill_rebuilt=True)
    metrics.record_required_block(cpu_restored=True)

    assert metrics.gpu_hit_ratio == 0.25
    assert metrics.cpu_restore_hit_ratio == 0.5
    assert metrics.prefill_miss_ratio == 0.25
    assert metrics.snapshot()["required_blocks"] == 4


def test_required_block_outcome_is_single_choice():
    metrics = V34Metrics()

    with pytest.raises(ValueError):
        metrics.hit_ratio.record_required_block(gpu_ready=True, cpu_restored=True)
