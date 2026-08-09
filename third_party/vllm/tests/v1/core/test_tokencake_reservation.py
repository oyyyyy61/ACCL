from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler


def _request(params):
    return SimpleNamespace(kv_transfer_params=params)


def test_tokencake_noncritical_request_preserves_full_pool():
    request = _request(
        {
            "tokencake_enabled": True,
            "tokencake_total_reserved_blocks": 40,
            "tokencake_critical": False,
        }
    )
    assert Scheduler._tokencake_reserved_blocks(request) == 40


def test_tokencake_critical_request_can_consume_its_share():
    request = _request(
        {
            "tokencake_enabled": True,
            "tokencake_total_reserved_blocks": 40,
            "tokencake_critical": True,
            "tokencake_agent_reserved_blocks": 15,
        }
    )
    assert Scheduler._tokencake_reserved_blocks(request) == 25


def test_tokencake_reservation_metadata_is_clamped():
    request = _request(
        {
            "tokencake_enabled": True,
            "tokencake_total_reserved_blocks": 10,
            "tokencake_critical": True,
            "tokencake_agent_reserved_blocks": 100,
        }
    )
    assert Scheduler._tokencake_reserved_blocks(request) == 0


def test_non_tokencake_request_has_no_reservation():
    assert Scheduler._tokencake_reserved_blocks(_request(None)) == 0


def test_kv_cache_snapshot_uses_real_block_pool_counters():
    scheduler = Scheduler.__new__(Scheduler)
    block_pool = SimpleNamespace(
        num_gpu_blocks=101,
        prefix_cache_evicted_blocks=7,
        get_num_free_blocks=lambda: 25,
        get_ttl_retention_snapshot=lambda: {
            "active_protected_hashes": 3,
            "expired_blocks": 2,
        },
    )
    scheduler.kv_cache_manager = SimpleNamespace(block_pool=block_pool)
    scheduler._kv_usage_interval_peak = 0.8

    assert scheduler.get_kv_cache_snapshot() == {
        "total_blocks": 100,
        "used_blocks": 75,
        "free_blocks": 25,
        "usage_ratio": 0.75,
        "interval_peak_used_blocks": 80,
        "interval_peak_usage_ratio": 0.8,
        "prefix_cache_evicted_blocks": 7,
        "ttl_retention": {
            "active_protected_hashes": 3,
            "expired_blocks": 2,
        },
    }
    assert scheduler._kv_usage_interval_peak == 0.75
