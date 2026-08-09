import time
from types import SimpleNamespace

from offload.integrations.vllm010_continuum import ContinuumScheduler
from vllm.v1.request import RequestStatus


class FakeKVCacheManager:
    def __init__(self):
        self.freed = []

    def get_block_ids(self, request_id):
        return ([1, 2, 3],)

    def free(self, request):
        self.freed.append(request.request_id)


def _request(
    request_id="req-1",
    ttl_ms=100.0,
    *,
    program_id="program-1",
    program_order=2,
    headroom_fraction=0.0,
    reward_ms=10.0,
):
    return SimpleNamespace(
        request_id=request_id,
        kv_transfer_params={
            "continuum_enabled": True,
            "continuum_program_id": program_id,
            "continuum_program_order": program_order,
            "continuum_ttl_ms": ttl_ms,
            "continuum_last_turn": False,
            "continuum_turn_index": 0,
            "continuum_pin_headroom_fraction": headroom_fraction,
            "continuum_ttl_decision": {"selected_reward_ms": reward_ms},
        },
    )


def _scheduler():
    scheduler = ContinuumScheduler.__new__(ContinuumScheduler)
    scheduler.continuum_pins = {}
    scheduler.continuum_stats = {
        "pin_events": 0,
        "pinned_blocks": 0,
        "priority_arrivals": 0,
        "resume_events": 0,
        "resume_cached_tokens": 0,
        "reuse_unpins": 0,
        "expired_unpins": 0,
        "forced_unpins": 0,
        "replaced_unpins": 0,
        "continuation_reused": 0,
        "continuation_evicted": 0,
        "preemption_output_repairs": 0,
        "pressure_unpins": 0,
        "pressure_rejected_pins": 0,
        "request_preemptions": 0,
        "preemption_stall_ms": 0.0,
        "pinned_block_ms": 0.0,
        "reuse_pinned_block_ms": 0.0,
        "expired_pinned_block_ms": 0.0,
        "forced_pinned_block_ms": 0.0,
        "replaced_pinned_block_ms": 0.0,
        "pressure_pinned_block_ms": 0.0,
        "reuse_retained_tokens": 0,
        "expired_released_tokens": 0,
        "forced_released_tokens": 0,
        "replaced_released_tokens": 0,
        "pressure_released_tokens": 0,
    }
    scheduler._continuum_last_finish_event = {}
    scheduler._continuum_arrival_mono = {}
    scheduler._continuum_queue_wait_ms = {}
    scheduler._continuum_arrival_state = {}
    scheduler._continuum_reuse_scheduled = set()
    scheduler._continuum_last_release = {}
    scheduler._continuum_preemption_started_mono = {}
    scheduler._continuum_preemption_stall_ms = {}
    scheduler._continuum_preemption_counts = {}
    scheduler._continuum_trace_file = None
    scheduler.kv_cache_manager = FakeKVCacheManager()
    scheduler.requests = {}
    scheduler.waiting = []
    return scheduler


def test_scheduler_pins_and_releases_finished_request_blocks():
    scheduler = _scheduler()
    request = _request()
    scheduler.requests[request.request_id] = request

    scheduler._free_blocks(request)

    assert scheduler.continuum_pins["program-1"].block_count == 3
    assert scheduler.kv_cache_manager.freed == []
    assert scheduler.continuum_stats["pin_events"] == 1

    scheduler._release_pin("program-1", reason="reuse")

    assert scheduler.kv_cache_manager.freed == ["req-1"]
    assert scheduler.continuum_stats["reuse_unpins"] == 1
    assert scheduler.continuum_stats["pinned_block_ms"] >= 0.0
    assert scheduler.continuum_stats["reuse_pinned_block_ms"] >= 0.0
    assert scheduler._continuum_last_release["program-1"]["block_count"] == 3
    assert "residency_ms" in scheduler._continuum_last_release["program-1"]
    assert scheduler._continuum_last_release["program-1"]["reason"] == "reuse"


def test_scheduler_expires_pin_without_waiting_continuation():
    scheduler = _scheduler()
    request = _request(ttl_ms=1.0)
    scheduler.requests[request.request_id] = request
    scheduler._free_blocks(request)
    scheduler.continuum_pins["program-1"].deadline_mono = time.monotonic() - 1.0

    scheduler._expire_pins()

    assert not scheduler.continuum_pins
    assert scheduler.kv_cache_manager.freed == ["req-1"]
    assert scheduler.continuum_stats["expired_unpins"] == 1


def test_scheduler_classifies_prior_kv_outcome_without_cache_hit_heuristic():
    scheduler = _scheduler()
    scheduler._continuum_last_release["program-1"] = {
        "reason": "forced",
        "turn_index": 0,
        "time_mono": time.monotonic(),
    }

    assert (
        scheduler._arrival_status(
            program_id="program-1",
            turn_index=1,
            pin_is_prior_turn=False,
        )
        == "forced"
    )
    assert (
        scheduler._prior_kv_outcome(
            turn_index=1,
            reused=False,
            arrival_state={"status": "active", "release_after_arrival": "forced"},
        )
        == "forced"
    )
    assert (
        scheduler._prior_kv_outcome(
            turn_index=1,
            reused=True,
            arrival_state={"status": "active", "release_after_arrival": None},
        )
        == "reused"
    )


def test_scheduler_repairs_vllm010_priority_preemption_output():
    scheduler = _scheduler()
    preempted = SimpleNamespace(
        request_id="preempted",
        status=RequestStatus.PREEMPTED,
        num_computed_tokens=123,
    )
    running = SimpleNamespace(
        request_id="running",
        status=RequestStatus.RUNNING,
        num_computed_tokens=5,
    )
    scheduler.requests = {"preempted": preempted, "running": running}
    output = SimpleNamespace(
        num_scheduled_tokens={"preempted": 70, "running": 1},
        total_num_scheduled_tokens=71,
        scheduled_spec_decode_tokens={"preempted": [1]},
        scheduled_encoder_inputs={"preempted": [0]},
    )

    scheduler._repair_preempted_scheduler_output(output)

    assert output.num_scheduled_tokens == {"running": 1}
    assert output.total_num_scheduled_tokens == 1
    assert output.scheduled_spec_decode_tokens == {}
    assert output.scheduled_encoder_inputs == {}
    assert preempted.num_computed_tokens == 0
    assert scheduler.continuum_stats["preemption_output_repairs"] == 1


def test_scheduler_rejects_pin_that_would_violate_headroom():
    scheduler = _scheduler()
    scheduler.kv_cache_manager.block_pool = SimpleNamespace(
        num_gpu_blocks=100,
        get_num_free_blocks=lambda: 4,
    )
    request = _request(headroom_fraction=0.05)
    scheduler.requests[request.request_id] = request

    admitted = scheduler._admit_pin(
        request.kv_transfer_params,
        candidate_utility_density=10.0 / 3.0,
    )

    assert admitted is False
