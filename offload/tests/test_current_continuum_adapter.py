import inspect
import itertools
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from offload.integrations.vllm_current_continuum import (
    CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
    CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
    CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
    HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
    HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX,
    ContinuumHardAdmissionProbe,
    ContinuumV6PressureAction,
    ContinuumV6PressureVictim,
    CurrentVLLMContinuumAdapter,
    CurrentVLLMContinuumScheduler,
)


def _hard_params(
    *,
    program_id: str = "workflow-a",
    program_order: int = 0,
    turn_index: int = 0,
    total_turns: int = 2,
    ttl_ms: float = 10000.0,
    prompt_tokens: int = 32,
    arrival_max_ms: float = 15000.0,
    logical_ttl_ms: float | None = None,
    event_time_enabled: bool = False,
    initial_continuation_state: str = "unresolved",
    initial_continuation_latched: bool = False,
    critical_path_weight: float = 0.0,
    dependency_wait_class: str | None = None,
    dependency_wait_deadline_mono: float | None = None,
    admission_policy: str = "observe_only",
    episode_min_attempts: int = 2,
    episode_min_blocked_ms: float = 0.0,
    subset_limit: int = 3,
    overlimit_policy: str = HARD_ADMISSION_OVERLIMIT_RELEASE_ALL,
    adaptive_headroom_max_extra_leases: int = 1,
    adaptive_headroom_max_extra_blocks: int = 128,
    adaptive_headroom_off_critical_non_confirmed_only: bool = False,
):
    return CurrentVLLMContinuumAdapter(block_size=16).build_kv_params(
        program_id=program_id,
        program_order=program_order,
        turn_index=turn_index,
        total_turns=total_turns,
        tool_name="search",
        ttl_ms=ttl_ms,
        mode="p0b1_hard",
        prompt_tokens=prompt_tokens,
        trace_file=f"/tmp/{program_id}.jsonl",
        hard_lease_enabled=True,
        hard_lease_arrival_max_ms=arrival_max_ms,
        hard_lease_logical_ttl_ms=logical_ttl_ms,
        hard_lease_event_time_enabled=event_time_enabled,
        hard_lease_initial_continuation_state=initial_continuation_state,
        hard_lease_initial_continuation_latched=initial_continuation_latched,
        hard_lease_critical_path_weight=critical_path_weight,
        hard_lease_dependency_wait_class=dependency_wait_class,
        hard_lease_dependency_wait_deadline_mono=(dependency_wait_deadline_mono),
        hard_admission_policy=admission_policy,
        hard_admission_episode_min_attempts=episode_min_attempts,
        hard_admission_episode_min_blocked_ms=episode_min_blocked_ms,
        hard_admission_subset_limit=subset_limit,
        hard_admission_overlimit_policy=overlimit_policy,
        hard_admission_adaptive_headroom_max_extra_leases=(
            adaptive_headroom_max_extra_leases
        ),
        hard_admission_adaptive_headroom_max_extra_blocks=(
            adaptive_headroom_max_extra_blocks
        ),
        hard_admission_adaptive_headroom_off_critical_non_confirmed_only=(
            adaptive_headroom_off_critical_non_confirmed_only
        ),
        run_id="p0b1-run",
        phase="p0b1",
    )


def _request(request_id: str, params, *, num_blocks: int = 2):
    return SimpleNamespace(
        request_id=request_id,
        priority=0,
        status=RequestStatus.WAITING,
        kv_transfer_params=params,
        ownership_epoch=0,
        offload_owner=None,
        stream_prefill_session_id=None,
        stream_prefill=False,
        resumable=False,
        all_token_ids=list(range(num_blocks * 16)),
        block_hashes=[BlockHash(bytes([index + 1])) for index in range(num_blocks)],
        lora_request=None,
        mm_features=[],
        cache_salt=None,
        prompt_embeds=None,
        _prompt_embeds_per_block_hashes={},
        has_encoder_inputs=lambda: False,
    )


def _cache_request_blocks(pool: BlockPool, request, num_blocks: int = 2):
    blocks = pool.get_new_blocks(num_blocks)
    pool.cache_full_blocks(
        request=request,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=num_blocks,
        block_size=16,
        kv_cache_group_id=0,
    )
    return blocks


class _ProbeCoordinator:
    def __init__(self, request_blocks):
        self.request_blocks = request_blocks

    def get_blocks(self, request_id):
        return (self.request_blocks.get(request_id, []),)


def _bare_scheduler(
    pool,
    request_blocks=None,
    *,
    hard_retention_limit=16,
    v6_pressure_action_limit=16384,
    bypass_scope=True,
):
    scheduler = CurrentVLLMContinuumScheduler.__new__(CurrentVLLMContinuumScheduler)
    scheduler.block_size = 16
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=pool,
        coordinator=_ProbeCoordinator(request_blocks or {}),
    )
    scheduler._initialize_continuum_state(
        hard_retention_limit,
        continuum_v6_pressure_action_limit=v6_pressure_action_limit,
    )
    if bypass_scope:
        scheduler._validate_hard_lease_scope = lambda request: None
    return scheduler


def _hard_retention(scheduler, request, params, lease):
    record = scheduler._hard_retention_record(
        request,
        params=params,
        lease=lease,
    )
    key = scheduler._hard_retention_key(
        params,
        expected_child_turn=int(params["continuum_turn_index"]) + 1,
    )
    scheduler._continuum_hard_retention[key] = record
    return key, record


def _allocation_probe(request_id: str, *, feasible_now: bool):
    probe = Mock(spec=ContinuumHardAdmissionProbe)
    probe.request_id = request_id
    probe.revocation_applied = False
    probe.counterfactual = SimpleNamespace(
        feasible_now=feasible_now,
        feasible_after=feasible_now,
        marginal_reclaimable_blocks=0,
        candidate_overlap_blocks=0,
        effective_capacity_gain=0,
        kv_admission_flip=False,
    )
    return probe


def _real_scheduler(
    monkeypatch,
    *,
    max_num_seqs=2,
    num_blocks=8,
    long_prefill_token_threshold=0,
):
    from tests.v1.core import utils as scheduler_utils
    from vllm.config import DeviceConfig

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(
        scheduler_utils,
        "Scheduler",
        CurrentVLLMContinuumScheduler,
    )
    create_kwargs = {
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": 64,
        "enable_chunked_prefill": False,
        "enable_prefix_caching": True,
        "num_blocks": num_blocks,
        "block_size": 16,
        "max_model_len": 64,
        "long_prefill_token_threshold": long_prefill_token_threshold,
        "skip_tokenizer_init": True,
    }
    if "device" in inspect.signature(scheduler_utils.create_scheduler).parameters:
        create_kwargs["device"] = "cpu"
    else:
        config_type = scheduler_utils.VllmConfig

        def cpu_vllm_config(*args, **kwargs):
            kwargs.setdefault("device_config", DeviceConfig(device="cpu"))
            return config_type(*args, **kwargs)

        monkeypatch.setattr(scheduler_utils, "VllmConfig", cpu_vllm_config)
    return scheduler_utils.create_scheduler(**create_kwargs)


def test_hard_policy_failure_status_preserves_bounded_error_message():
    scheduler = CurrentVLLMContinuumScheduler.__new__(CurrentVLLMContinuumScheduler)
    scheduler._initialize_continuum_state(16)
    error_message = "lease invariant failed: " + ("x" * 600)

    scheduler._record_hard_policy_failure(
        SimpleNamespace(request_id="request-a"),
        stage="source_retention_prepare",
        error=RuntimeError(error_message),
    )

    assert scheduler.get_continuum_hard_scientific_status() == {
        "valid": False,
        "policy_failure_count": 1,
        "first_failure": {
            "request_id": "request-a",
            "stage": "source_retention_prepare",
            "error_type": "RuntimeError",
            "error_message": error_message[:512],
        },
    }


def test_current_adapter_builds_gpu_only_ttl_intent():
    adapter = CurrentVLLMContinuumAdapter(block_size=16)

    params = adapter.build_kv_params(
        program_id="program-3",
        program_order=3,
        turn_index=1,
        total_turns=4,
        tool_name="search",
        ttl_ms=125.0,
        mode="adaptive_ttl",
        prompt_tokens=70,
        ttl_decision={"objective_ms": 10.0},
        arrival_claim_enabled=True,
        arrival_claim_max_ms=750.0,
    )

    assert params["continuum_adapter"] == "current_vllm_v1"
    assert params["continuum_cpu_connector_enabled"] is False
    assert params["kv_policy_scope"] == "ttl_only"
    assert params["kv_segments"][0]["logical_block_range"] == [0, 4]
    assert params["kv_segments"][0]["ttl_duration"] == 125.0
    assert params["kv_policy_intents"][0]["logical_block_ids"] == [0, 1, 2, 3]
    assert params["continuum_arrival_claim_enabled"] is True
    assert params["continuum_arrival_claim_max_ms"] == 750.0


def test_current_adapter_builds_hard_only_intent_with_complete_lineage():
    params = _hard_params()

    assert params["kv_policy_scope"] == "hard_lease_only"
    assert [intent["action"] for intent in params["kv_policy_intents"]] == [
        "keep_gpu_hard_leased"
    ]
    assert all(
        intent["action"] != "keep_gpu_protected"
        for intent in params["kv_policy_intents"]
    )
    assert params["kv_segments"][0]["ttl_state"] == "hard_leased"
    assert params["continuum_workflow_id"] == "workflow-a"
    assert params["offload_workflow_id"] == "workflow-a"
    assert params["offload_run_id"] == "p0b1-run"
    assert params["offload_phase"] == "p0b1"
    assert params["offload_trace_file"] == "/tmp/workflow-a.jsonl"
    assert params["offload_trace_id"].endswith("workflow-a:turn-0")
    assert params["continuum_arrival_claim_enabled"] is False
    assert params["continuum_cpu_connector_enabled"] is False


def test_current_adapter_accepts_value_aware_selective_policy():
    params = _hard_params(
        admission_policy="selective_episode_v3",
        subset_limit=4,
    )

    assert params["continuum_hard_admission_policy"] == "selective_episode_v3"
    assert params["continuum_hard_admission_subset_limit"] == 4


def test_current_adapter_accepts_critical_path_selective_policy():
    params = _hard_params(
        admission_policy="selective_episode_v4",
        initial_continuation_state="critical_pending",
        critical_path_weight=2.0,
        subset_limit=4,
    )

    assert params["continuum_hard_admission_policy"] == "selective_episode_v4"
    assert (
        params["continuum_hard_lease_initial_continuation_state"] == "critical_pending"
    )
    assert params["continuum_hard_lease_critical_path_weight"] == 2.0


def test_current_adapter_accepts_online_expected_loss_policy():
    params = _hard_params(
        admission_policy="selective_episode_v5",
        initial_continuation_state="critical_pending",
        critical_path_weight=123.5,
        subset_limit=6,
    )

    assert params["continuum_hard_admission_policy"] == "selective_episode_v5"
    assert params["continuum_hard_lease_critical_path_weight"] == 123.5
    assert params["continuum_hard_admission_subset_limit"] == 6
    assert (
        params[
            "continuum_hard_admission_adaptive_headroom_"
            "off_critical_non_confirmed_only"
        ]
        is False
    )


def test_current_adapter_enables_bounded_headroom_extra_eligibility():
    params = _hard_params(
        admission_policy="selective_episode_v5_adaptive_headroom",
        adaptive_headroom_off_critical_non_confirmed_only=True,
    )

    assert (
        params[
            "continuum_hard_admission_adaptive_headroom_"
            "off_critical_non_confirmed_only"
        ]
        is True
    )


def test_current_adapter_accepts_budget_matched_criticality_blind_policy():
    params = _hard_params(
        admission_policy=CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
        subset_limit=4,
        adaptive_headroom_max_extra_leases=1,
        adaptive_headroom_max_extra_blocks=128,
    )

    assert (
        params["continuum_hard_admission_policy"]
        == CRITICALITY_BLIND_BUDGET_MATCHED_POLICY
    )


def test_current_adapter_accepts_deficit_matched_criticality_blind_policy():
    params = _hard_params(
        admission_policy=CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY,
        subset_limit=4,
        adaptive_headroom_max_extra_leases=1,
        adaptive_headroom_max_extra_blocks=128,
    )

    assert (
        params["continuum_hard_admission_policy"]
        == CRITICALITY_BLIND_DEFICIT_MATCHED_POLICY
    )


def test_current_adapter_accepts_capacity_matched_criticality_blind_policy():
    params = _hard_params(
        admission_policy=CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY,
        subset_limit=4,
        adaptive_headroom_max_extra_leases=1,
        adaptive_headroom_max_extra_blocks=128,
    )

    assert (
        params["continuum_hard_admission_policy"]
        == CRITICALITY_BLIND_CAPACITY_MATCHED_POLICY
    )

@pytest.mark.parametrize(
    "wait_class",
    ["immediate_child_pending", "fanout_join_pending"],
)
def test_current_adapter_accepts_dependency_wait_metadata(wait_class):
    deadline_mono = (
        time.monotonic() + 10.0 if wait_class == "fanout_join_pending" else None
    )

    params = _hard_params(
        dependency_wait_class=wait_class,
        dependency_wait_deadline_mono=deadline_mono,
    )

    assert params["continuum_hard_lease_dependency_wait_class"] == wait_class
    assert params["continuum_hard_lease_dependency_wait_deadline_mono"] == deadline_mono


@pytest.mark.parametrize(
    ("wait_class", "deadline_mono", "message"),
    [
        ("workflow_node_name", 1.0, "unsupported"),
        ("immediate_child_pending", 1.0, "pending event"),
        ("fanout_join_pending", None, "requires an absolute deadline"),
        (None, 1.0, "requires a dependency wait class"),
        ("fanout_join_pending", True, "finite and positive"),
        ("fanout_join_pending", float("nan"), "finite and positive"),
    ],
)
def test_current_adapter_rejects_invalid_dependency_wait_metadata(
    wait_class,
    deadline_mono,
    message,
):
    with pytest.raises(ValueError, match=message):
        _hard_params(
            dependency_wait_class=wait_class,
            dependency_wait_deadline_mono=deadline_mono,
        )


def test_scheduler_revalidates_dependency_wait_metadata():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    params = _hard_params()
    params["continuum_hard_lease_dependency_wait_class"] = "researcher_pending"
    params["continuum_hard_lease_dependency_wait_deadline_mono"] = (
        time.monotonic() + 1.0
    )

    with pytest.raises(ValueError, match="unsupported"):
        scheduler._validate_hard_request_configuration(
            _request("invalid-wait-class", params),
            params,
        )


def test_initial_critical_state_is_atomic_with_retention_creation():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    params = _hard_params(
        admission_policy="selective_episode_v4",
        event_time_enabled=True,
        logical_ttl_ms=20.0,
        initial_continuation_state="critical_pending",
        initial_continuation_latched=True,
        critical_path_weight=1.0,
    )
    request = _request("source", params)
    blocks = _cache_request_blocks(pool, request)
    lease = pool.acquire_hard_kv_lease(
        request.request_id,
        blocks,
        max_hold_ms=1000.0,
    )

    _, record = _hard_retention(scheduler, request, params, lease)

    assert record["continuation_state"] == "critical_pending"
    assert record["continuation_eligibility_latched"] is True
    assert record["continuation_eligibility_event_mono"] == lease.acquired_at
    assert record["continuation_eligibility_state"] == "critical_pending"
    assert record["critical_path_weight"] == 1.0

    params["continuum_client_submit_mono"] = lease.acquired_at + 0.100
    arrival = scheduler._hard_arrival_event_status(
        record,
        params,
        scheduler_arrival_mono=lease.acquired_at + 0.200,
    )

    assert arrival["eligible"] is True
    assert arrival["mode"] == "continuation_state_latch"


def test_initial_continuation_latch_rejects_noncritical_or_legacy_mode():
    with pytest.raises(ValueError, match="requires critical_pending event-time mode"):
        _hard_params(initial_continuation_latched=True)
    with pytest.raises(ValueError, match="requires critical_pending event-time mode"):
        _hard_params(
            initial_continuation_state="critical_pending",
            initial_continuation_latched=True,
        )


def test_value_subset_key_keeps_arrival_and_reclaim_ahead_of_ttl():
    def subset(lease_id, *, arrived, reclaim, ttl_value):
        return SimpleNamespace(
            lease_ids=(lease_id,),
            arrived_lease_count=arrived,
            retained_tokens=16,
            logical_ttl_token_ms=ttl_value,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
            ),
        )

    lower_reclaim = subset("a", arrived=0, reclaim=63, ttl_value=640.0)
    lower_ttl = subset("b", arrived=0, reclaim=64, ttl_value=160.0)
    assert (
        min(
            (lower_reclaim, lower_ttl),
            key=CurrentVLLMContinuumScheduler._hard_admission_value_subset_key,
        )
        is lower_reclaim
    )

    unarrived = subset("c", arrived=0, reclaim=64, ttl_value=640.0)
    arrived = subset("d", arrived=1, reclaim=63, ttl_value=160.0)
    assert (
        min(
            (unarrived, arrived),
            key=CurrentVLLMContinuumScheduler._hard_admission_value_subset_key,
        )
        is unarrived
    )

    equal_cost_high_ttl = subset("e", arrived=0, reclaim=64, ttl_value=640.0)
    equal_cost_low_ttl = subset("f", arrived=0, reclaim=64, ttl_value=160.0)
    assert (
        min(
            (equal_cost_high_ttl, equal_cost_low_ttl),
            key=CurrentVLLMContinuumScheduler._hard_admission_value_subset_key,
        )
        is equal_cost_low_ttl
    )


def test_critical_selector_prioritizes_path_before_reclaim_band():
    def subset(
        lease_id,
        *,
        reclaim,
        pending,
        critical_weight,
        remaining,
        retained_tokens,
    ):
        return SimpleNamespace(
            lease_ids=(lease_id,),
            arrived_lease_count=0,
            confirmed_pending_lease_count=pending,
            critical_pending_lease_count=0,
            critical_path_weight=critical_weight,
            retained_tokens=retained_tokens,
            logical_ttl_token_ms=retained_tokens * 100.0,
            remaining_horizon_token_ms=remaining,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
            ),
        )

    minimum_reclaim_pending = subset(
        "pending",
        reclaim=63,
        pending=1,
        critical_weight=1.0,
        remaining=16.0,
        retained_tokens=16,
    )
    terminal = subset(
        "terminal",
        reclaim=65,
        pending=0,
        critical_weight=0.0,
        remaining=6400.0,
        retained_tokens=4096,
    )
    outside_band_terminal = subset(
        "outside",
        reclaim=67,
        pending=0,
        critical_weight=0.0,
        remaining=0.0,
        retained_tokens=1,
    )

    selected = CurrentVLLMContinuumScheduler._hard_admission_select_critical_subset(
        [minimum_reclaim_pending, terminal, outside_band_terminal]
    )

    assert selected is terminal


def test_expected_loss_selector_can_release_two_low_value_uncertain_leases():
    def subset(lease_ids, *, reclaim, confirmed, critical, weight):
        retained_tokens = reclaim * 16
        return SimpleNamespace(
            lease_ids=lease_ids,
            arrived_lease_count=0,
            confirmed_pending_lease_count=confirmed,
            critical_pending_lease_count=critical,
            critical_path_weight=weight,
            retained_tokens=retained_tokens,
            logical_ttl_token_ms=retained_tokens * 20.0,
            remaining_horizon_token_ms=retained_tokens * 10.0,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
            ),
        )

    one_large_high_value = subset(
        ("large",),
        reclaim=128,
        confirmed=0,
        critical=1,
        weight=180.0,
    )
    two_small_low_value = subset(
        ("small-a", "small-b"),
        reclaim=96,
        confirmed=0,
        critical=2,
        weight=8.0,
    )

    v4 = CurrentVLLMContinuumScheduler._hard_admission_select_critical_subset(
        [one_large_high_value, two_small_low_value]
    )
    v5 = CurrentVLLMContinuumScheduler._hard_admission_select_expected_loss_subset(
        [one_large_high_value, two_small_low_value]
    )

    assert v4 is one_large_high_value
    assert v5 is two_small_low_value


def test_expected_loss_selector_keeps_confirmed_continuation_guard():
    def subset(lease_id, *, confirmed, weight):
        return SimpleNamespace(
            lease_ids=(lease_id,),
            arrived_lease_count=0,
            confirmed_pending_lease_count=confirmed,
            critical_pending_lease_count=1 - confirmed,
            critical_path_weight=weight,
            retained_tokens=16,
            logical_ttl_token_ms=320.0,
            remaining_horizon_token_ms=160.0,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=1,
            ),
        )

    confirmed = subset("confirmed", confirmed=1, weight=1.0)
    uncertain = subset("uncertain", confirmed=0, weight=100.0)

    selected = (
        CurrentVLLMContinuumScheduler._hard_admission_select_expected_loss_subset(
            [confirmed, uncertain]
        )
    )

    assert selected is uncertain


def test_adaptive_headroom_preserves_v5_base_and_adds_one_ranked_lease():
    def subset(lease_ids, *, reclaim, critical, weight, arrived=0, confirmed=0):
        retained_tokens = reclaim * 16
        return SimpleNamespace(
            lease_ids=lease_ids,
            arrived_lease_count=arrived,
            confirmed_pending_lease_count=confirmed,
            critical_pending_lease_count=critical,
            critical_path_weight=weight,
            retained_tokens=retained_tokens,
            logical_ttl_token_ms=retained_tokens * 20.0,
            remaining_horizon_token_ms=retained_tokens * 10.0,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
                kv_admission_flip=True,
            ),
        )

    base = subset(("base",), reclaim=8, critical=0, weight=0.0)
    low_loss_extension = subset(("base", "low"), reclaim=64, critical=1, weight=1.0)
    high_loss_extension = subset(("base", "high"), reclaim=64, critical=1, weight=9.0)

    selected = (
        CurrentVLLMContinuumScheduler._hard_admission_select_adaptive_headroom_subset(
            [base, high_loss_extension, low_loss_extension],
            base,
            max_extra_leases=1,
            max_extra_blocks=64,
        )
    )

    assert selected is low_loss_extension
    assert set(base.lease_ids) < set(selected.lease_ids)


def test_adaptive_headroom_allows_confirmed_but_rejects_arrived_and_over_budget():
    def subset(lease_ids, *, reclaim, arrived=0, confirmed=0):
        return SimpleNamespace(
            lease_ids=lease_ids,
            arrived_lease_count=arrived,
            confirmed_pending_lease_count=confirmed,
            critical_pending_lease_count=0,
            critical_path_weight=0.0,
            retained_tokens=16,
            logical_ttl_token_ms=16.0,
            remaining_horizon_token_ms=8.0,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
                kv_admission_flip=True,
            ),
        )

    base = subset(("base",), reclaim=8)
    arrived = subset(("base", "arrived"), reclaim=16, arrived=1)
    confirmed = subset(("base", "confirmed"), reclaim=16, confirmed=1)
    over_budget = subset(("base", "large"), reclaim=137)

    selected = (
        CurrentVLLMContinuumScheduler._hard_admission_select_adaptive_headroom_subset(
            [base, arrived, confirmed, over_budget],
            base,
            max_extra_leases=1,
            max_extra_blocks=128,
        )
    )

    assert selected is confirmed


def test_adaptive_headroom_eligibility_only_adds_off_critical_unconfirmed_extra():
    def subset(lease_ids, *, reclaim, confirmed=0, critical=0, weight=0.0):
        return SimpleNamespace(
            lease_ids=lease_ids,
            arrived_lease_count=0,
            confirmed_pending_lease_count=confirmed,
            critical_pending_lease_count=critical,
            critical_path_weight=weight,
            retained_tokens=16,
            logical_ttl_token_ms=16.0,
            remaining_horizon_token_ms=8.0,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
                kv_admission_flip=True,
            ),
        )

    base = subset(("base",), reclaim=8)
    confirmed = subset(("base", "confirmed"), reclaim=16, confirmed=1)
    critical = subset(("base", "critical"), reclaim=16, critical=1)
    off_critical = subset(("base", "off-critical"), reclaim=16)

    only_ineligible = (
        CurrentVLLMContinuumScheduler._hard_admission_select_adaptive_headroom_subset(
            [base, confirmed, critical],
            base,
            max_extra_leases=1,
            max_extra_blocks=128,
            off_critical_non_confirmed_extra_only=True,
        )
    )
    eligible = (
        CurrentVLLMContinuumScheduler._hard_admission_select_adaptive_headroom_subset(
            [base, confirmed, critical, off_critical],
            base,
            max_extra_leases=1,
            max_extra_blocks=128,
            off_critical_non_confirmed_extra_only=True,
        )
    )

    assert only_ineligible is base
    assert eligible is off_critical


def test_criticality_blind_selector_matches_aware_budget_and_uses_only_cost():
    def subset(
        lease_ids,
        *,
        reclaim,
        horizon,
        ttl,
        retained=32,
        arrived=0,
        flip=True,
    ):
        return SimpleNamespace(
            lease_ids=lease_ids,
            arrived_lease_count=arrived,
            retained_tokens=retained,
            remaining_horizon_token_ms=horizon,
            logical_ttl_token_ms=ttl,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
                kv_admission_flip=flip,
            ),
        )

    aware = subset(("cheap", "protected"), reclaim=10, horizon=300.0, ttl=300.0)
    blind = subset(("cheap", "other"), reclaim=10, horizon=100.0, ttl=100.0)
    wrong_arrival = subset(
        ("cheap", "arrived"),
        reclaim=10,
        horizon=1.0,
        ttl=1.0,
        arrived=1,
    )
    wrong_count = subset(("single",), reclaim=10, horizon=1.0, ttl=1.0)
    wrong_reclaim = subset(
        ("cheap", "larger"),
        reclaim=11,
        horizon=1.0,
        ttl=1.0,
    )

    selected, matched_count = (
        CurrentVLLMContinuumScheduler._hard_admission_select_blind_budget_matched_subset(
            [aware, blind, wrong_arrival, wrong_count, wrong_reclaim],
            aware,
        )
    )

    assert selected is blind
    assert matched_count == 2
    assert selected.arrived_lease_count == aware.arrived_lease_count
    assert len(selected.lease_ids) == len(aware.lease_ids)
    assert (
        selected.counterfactual.marginal_reclaimable_blocks
        == aware.counterfactual.marginal_reclaimable_blocks
    )


def test_criticality_blind_selector_returns_aware_when_no_contrast_exists():
    aware = SimpleNamespace(
        lease_ids=("only-match",),
        arrived_lease_count=0,
        retained_tokens=16,
        remaining_horizon_token_ms=10.0,
        logical_ttl_token_ms=20.0,
        counterfactual=SimpleNamespace(
            marginal_reclaimable_blocks=1,
            kv_admission_flip=True,
        ),
    )

    selected, matched_count = (
        CurrentVLLMContinuumScheduler._hard_admission_select_blind_budget_matched_subset(
            [aware],
            aware,
        )
    )

    assert selected is aware
    assert matched_count == 1


def test_criticality_blind_budget_match_accepts_empty_no_action_budget():
    match = CurrentVLLMContinuumScheduler._hard_admission_blind_budget_matches
    subset = SimpleNamespace(
        lease_ids=("lease-1",),
        arrived_lease_count=0,
        counterfactual=SimpleNamespace(marginal_reclaimable_blocks=2),
    )

    assert match(None, None) is True
    assert match(subset, subset) is True
    assert match(subset, None) is False
    assert match(None, subset) is False


def test_criticality_blind_deficit_selector_uses_recomputation_cost_only():
    def subset(lease_ids, *, retained, reclaim, arrived=0, flip=True):
        return SimpleNamespace(
            lease_ids=lease_ids,
            arrived_lease_count=arrived,
            retained_tokens=retained,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
                kv_admission_flip=flip,
            ),
        )

    aware = subset(("critical", "large"), retained=200, reclaim=10)
    cheap = subset(("off-critical", "small"), retained=80, reclaim=7)
    wrong_arrival = subset(("arrived", "small"), retained=1, reclaim=10, arrived=1)
    wrong_count = subset(("one",), retained=1, reclaim=10)
    no_flip = subset(("blocked", "small"), retained=1, reclaim=2, flip=False)

    selected, matched_count = (
        CurrentVLLMContinuumScheduler._hard_admission_select_blind_deficit_matched_subset(
            [aware, cheap, wrong_arrival, wrong_count, no_flip],
            aware,
        )
    )

    assert selected is cheap
    assert matched_count == 2
    assert (
        CurrentVLLMContinuumScheduler._hard_admission_blind_deficit_matches(
            aware,
            selected,
        )
        is True
    )
    assert (
        CurrentVLLMContinuumScheduler._hard_admission_blind_budget_matches(
            aware,
            selected,
        )
        is False
    )


def test_capacity_matched_selector_forces_nearest_alternative_within_two_blocks():
    def subset(
        lease_ids,
        *,
        reclaim,
        horizon,
        ttl,
        retained=32,
        arrived=0,
        flip=True,
    ):
        return SimpleNamespace(
            lease_ids=lease_ids,
            arrived_lease_count=arrived,
            retained_tokens=retained,
            remaining_horizon_token_ms=horizon,
            logical_ttl_token_ms=ttl,
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
                kv_admission_flip=flip,
            ),
        )

    aware = subset(("aware-a", "aware-b"), reclaim=67, horizon=10.0, ttl=20.0)
    plus_one = subset(("blind-a", "blind-b"), reclaim=68, horizon=30.0, ttl=40.0)
    exact_alternative = subset(
        ("exact-a", "exact-b"), reclaim=67, horizon=50.0, ttl=60.0
    )
    plus_two = subset(("two-a", "two-b"), reclaim=69, horizon=2.0, ttl=2.0)
    too_far = subset(("far-a", "far-b"), reclaim=70, horizon=1.0, ttl=1.0)
    wrong_count = subset(("single",), reclaim=67, horizon=1.0, ttl=1.0)
    wrong_arrival = subset(
        ("arrived-a", "arrived-b"),
        reclaim=67,
        horizon=1.0,
        ttl=1.0,
        arrived=1,
    )
    no_flip = subset(
        ("blocked-a", "blocked-b"),
        reclaim=67,
        horizon=1.0,
        ttl=1.0,
        flip=False,
    )

    selected, matched_count, alternative_count = (
        CurrentVLLMContinuumScheduler._hard_admission_select_blind_capacity_matched_subset(
            [
                aware,
                plus_one,
                plus_two,
                exact_alternative,
                too_far,
                wrong_count,
                wrong_arrival,
                no_flip,
            ],
            aware,
        )
    )

    assert selected is exact_alternative
    assert matched_count == 4
    assert alternative_count == 3
    assert (
        CurrentVLLMContinuumScheduler._hard_admission_blind_capacity_matches(
            aware,
            plus_two,
        )
        is True
    )


def test_capacity_matched_selector_falls_back_to_aware_without_alternative():
    aware = SimpleNamespace(
        lease_ids=("aware",),
        arrived_lease_count=0,
        retained_tokens=32,
        remaining_horizon_token_ms=10.0,
        logical_ttl_token_ms=20.0,
        counterfactual=SimpleNamespace(
            marginal_reclaimable_blocks=67,
            kv_admission_flip=True,
        ),
    )
    too_far = SimpleNamespace(
        lease_ids=("too-far",),
        arrived_lease_count=0,
        retained_tokens=16,
        remaining_horizon_token_ms=1.0,
        logical_ttl_token_ms=1.0,
        counterfactual=SimpleNamespace(
            marginal_reclaimable_blocks=70,
            kv_admission_flip=True,
        ),
    )

    selected, matched_count, alternative_count = (
        CurrentVLLMContinuumScheduler._hard_admission_select_blind_capacity_matched_subset(
            [aware, too_far],
            aware,
        )
    )

    assert selected is aware
    assert matched_count == 1
    assert alternative_count == 0
    assert (
        CurrentVLLMContinuumScheduler._hard_admission_blind_capacity_matches(
            aware,
            too_far,
        )
        is False
    )


def test_capacity_matched_canary_rehearses_critical_victim_identity_contrast():
    deficit_blocks = 48
    lease_specs = {
        "low-a": {
            "blocks": 32,
            "confirmed": 0,
            "critical": 0,
            "weight": 0.0,
            "horizon": 100.0,
            "ttl": 100.0,
        },
        "low-b": {
            "blocks": 32,
            "confirmed": 0,
            "critical": 0,
            "weight": 0.0,
            "horizon": 100.0,
            "ttl": 100.0,
        },
        "low-c": {
            "blocks": 32,
            "confirmed": 0,
            "critical": 0,
            "weight": 0.0,
            "horizon": 100.0,
            "ttl": 100.0,
        },
        "confirmed-winner": {
            "blocks": 32,
            "confirmed": 1,
            "critical": 0,
            "weight": 100.0,
            "horizon": 1.0,
            "ttl": 1.0,
        },
        "fan-in": {
            "blocks": 92,
            "confirmed": 0,
            "critical": 1,
            "weight": 200.0,
            "horizon": 1000.0,
            "ttl": 1000.0,
        },
    }

    def subset(lease_ids):
        specs = [lease_specs[lease_id] for lease_id in lease_ids]
        reclaim = sum(spec["blocks"] for spec in specs)
        return SimpleNamespace(
            lease_ids=tuple(lease_ids),
            arrived_lease_count=0,
            confirmed_pending_lease_count=sum(
                spec["confirmed"] for spec in specs
            ),
            critical_pending_lease_count=sum(spec["critical"] for spec in specs),
            critical_path_weight=sum(spec["weight"] for spec in specs),
            retained_tokens=reclaim * 16,
            remaining_horizon_token_ms=sum(spec["horizon"] for spec in specs),
            logical_ttl_token_ms=sum(spec["ttl"] for spec in specs),
            counterfactual=SimpleNamespace(
                marginal_reclaimable_blocks=reclaim,
                kv_admission_flip=reclaim >= deficit_blocks,
            ),
        )

    lease_ids = tuple(lease_specs)
    subset_counterfactuals = [
        subset(candidate_ids)
        for size in range(1, len(lease_ids) + 1)
        for candidate_ids in itertools.combinations(lease_ids, size)
    ]
    single_sources = [
        candidate
        for candidate in subset_counterfactuals
        if len(candidate.lease_ids) == 1
        and candidate.lease_ids[0].startswith("low-")
    ]
    two_low_sources = next(
        candidate
        for candidate in subset_counterfactuals
        if candidate.lease_ids == ("low-a", "low-b")
    )

    assert all(
        candidate.counterfactual.kv_admission_flip is False
        for candidate in single_sources
    )
    assert two_low_sources.counterfactual.kv_admission_flip is True

    feasible = [
        candidate
        for candidate in subset_counterfactuals
        if candidate.counterfactual.kv_admission_flip
    ]
    immediate = (
        CurrentVLLMContinuumScheduler._hard_admission_select_expected_loss_subset(
            feasible
        )
    )
    aware = (
        CurrentVLLMContinuumScheduler._hard_admission_select_adaptive_headroom_subset(
            subset_counterfactuals,
            immediate,
            max_extra_leases=1,
            max_extra_blocks=128,
        )
    )

    assert set(immediate.lease_ids) == {"low-a", "low-b"}
    assert set(aware.lease_ids) == {"low-a", "low-b", "low-c"}
    assert aware.counterfactual.marginal_reclaimable_blocks == 96

    blind, matched_count, alternative_count = (
        CurrentVLLMContinuumScheduler._hard_admission_select_blind_capacity_matched_subset(
            subset_counterfactuals,
            aware,
            reclaim_tolerance_blocks=2,
        )
    )

    assert matched_count == 4
    assert alternative_count == 3
    assert len(blind.lease_ids) == len(aware.lease_ids) == 3
    assert blind.counterfactual.kv_admission_flip is True
    assert "confirmed-winner" in blind.lease_ids
    assert "fan-in" not in blind.lease_ids
    capacity_delta = (
        blind.counterfactual.marginal_reclaimable_blocks
        - aware.counterfactual.marginal_reclaimable_blocks
    )
    assert abs(capacity_delta) <= 2
    aware_critical_tuple = (
        aware.confirmed_pending_lease_count,
        aware.critical_path_weight,
        aware.critical_pending_lease_count,
    )
    blind_critical_tuple = (
        blind.confirmed_pending_lease_count,
        blind.critical_path_weight,
        blind.critical_pending_lease_count,
    )
    assert aware_critical_tuple == (0, 0.0, 0)
    assert blind_critical_tuple == (1, 100.0, 0)
    assert blind_critical_tuple != aware_critical_tuple


def test_continuation_state_update_marks_pending_then_releases_terminal():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    params = _hard_params(
        ttl_ms=250.0,
        logical_ttl_ms=20.0,
        event_time_enabled=True,
        critical_path_weight=0.25,
    )
    source = _request("continuation-state-source", params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    acquired_at = time.monotonic() - 0.200
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=acquired_at,
    )
    key, record = _hard_retention(scheduler, source, params, lease)

    with pytest.raises(ValueError, match="exceeds scheduler time"):
        scheduler.update_continuation_lease_state(
            "p0b1-run",
            "p0b1",
            "workflow-a",
            1,
            "critical_pending",
            time.monotonic() + 1.0,
            1.0,
        )

    critical_pending = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "critical_pending",
        acquired_at + 0.005,
        1.0,
    )

    assert critical_pending["status"] == "updated"
    assert record["continuation_state"] == "critical_pending"
    assert critical_pending["physical_deadline_mono"] > lease.deadline
    assert scheduler.continuum_stats["hard_continuation_critical_pending_updates"] == 1

    pending = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "confirmed_pending",
        acquired_at + 0.100,
        1.0,
    )

    assert pending["status"] == "updated"
    assert pending["eligibility_source"] == "continuation_state_latch"
    assert record["continuation_state"] == "confirmed_pending"
    assert record["continuation_eligibility_latched"] is True
    assert record["critical_path_weight"] == 1.0
    assert (
        pending["physical_deadline_mono"] == critical_pending["physical_deadline_mono"]
    )
    assert scheduler.continuum_stats["hard_continuation_pending_updates"] == 1
    with pytest.raises(ValueError, match="invalid continuation state transition"):
        scheduler.update_continuation_lease_state(
            "p0b1-run",
            "p0b1",
            "workflow-a",
            1,
            "critical_pending",
            time.monotonic(),
            1.0,
        )
    child_params = _hard_params(
        turn_index=1,
        ttl_ms=250.0,
        logical_ttl_ms=20.0,
        event_time_enabled=True,
    )
    child_params["continuum_client_submit_mono"] = acquired_at + 0.090
    with pytest.raises(ValueError, match="precedes confirmed continuation state"):
        scheduler._hard_arrival_event_status(
            record,
            child_params,
            scheduler_arrival_mono=acquired_at + 0.110,
        )
    child_params["continuum_client_submit_mono"] = acquired_at + 0.100
    arrival = scheduler._hard_arrival_event_status(
        record,
        child_params,
        scheduler_arrival_mono=acquired_at + 0.110,
    )
    assert arrival["mode"] == "continuation_state_latch"
    assert arrival["eligible"] is True
    assert arrival["logical_lateness_ms"] == pytest.approx(80.0)

    renewed = scheduler._renew_hard_prior(
        record,
        params=child_params,
        now=acquired_at + 0.110,
    )
    assert renewed.lease_id == lease.lease_id
    assert scheduler.continuum_stats["hard_renewed_leases"] == 1

    terminal = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "terminal_confirmed",
        acquired_at + 0.120,
        0.0,
    )

    assert terminal["status"] == "released"
    assert terminal["lease_id"] == lease.lease_id
    assert key not in scheduler._continuum_hard_retention
    assert pool.get_hard_kv_leases() == ()
    assert scheduler.continuum_stats["hard_continuation_terminal_updates"] == 1


def test_immediate_dependency_wait_renews_to_event_relative_deadline():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    acquired_at = time.monotonic()
    expected_deadline = acquired_at + 0.100
    params = _hard_params(
        ttl_ms=1000.0,
        logical_ttl_ms=800.0,
        arrival_max_ms=100.0,
        event_time_enabled=True,
        dependency_wait_class="immediate_child_pending",
    )
    source = _request("immediate-wait-source", params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=1000.0,
        now=acquired_at,
    )
    _, record = _hard_retention(scheduler, source, params, lease)

    result = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "critical_pending",
        acquired_at,
        1.0,
    )

    assert result["status"] == "updated"
    assert result["dependency_wait_class"] == "immediate_child_pending"
    assert result["dependency_wait_deadline_mono"] is None
    assert result["renewal_target_deadline_mono"] == pytest.approx(expected_deadline)
    assert result["physical_deadline_mono"] == pytest.approx(expected_deadline)
    assert record["physical_deadline_mono"] == pytest.approx(expected_deadline)
    assert record["effective_dependency_wait_deadline_mono"] == pytest.approx(
        expected_deadline
    )
    assert record["original_logical_deadline_mono"] == pytest.approx(
        acquired_at + 0.800
    )


def test_fanout_dependency_wait_is_clamped_by_original_logical_deadline():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    acquired_at = time.monotonic()
    dependency_deadline = acquired_at + 2.0
    params = _hard_params(
        ttl_ms=1000.0,
        logical_ttl_ms=200.0,
        event_time_enabled=True,
        dependency_wait_class="fanout_join_pending",
        dependency_wait_deadline_mono=dependency_deadline,
    )
    source = _request("fanout-wait-source", params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=1000.0,
        now=acquired_at,
    )
    _, record = _hard_retention(scheduler, source, params, lease)

    result = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "confirmed_pending",
        acquired_at,
        1.0,
    )

    logical_deadline = acquired_at + 0.200
    assert result["status"] == "updated"
    assert result["dependency_wait_class"] == "fanout_join_pending"
    assert result["renewal_target_deadline_mono"] == pytest.approx(logical_deadline)
    assert result["physical_deadline_mono"] == pytest.approx(logical_deadline)
    assert record["dependency_wait_deadline_mono"] == dependency_deadline


def test_dependency_wait_event_at_deadline_is_late_and_released():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    acquired_at = time.monotonic() - 0.100
    dependency_deadline = acquired_at + 0.050
    params = _hard_params(
        ttl_ms=5000.0,
        logical_ttl_ms=1000.0,
        event_time_enabled=True,
        dependency_wait_class="fanout_join_pending",
        dependency_wait_deadline_mono=dependency_deadline,
    )
    source = _request("deadline-equality-source", params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=5000.0,
        now=acquired_at,
    )
    key, _ = _hard_retention(scheduler, source, params, lease)

    result = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "confirmed_pending",
        dependency_deadline,
        1.0,
    )

    assert result["status"] == "late"
    assert result["late_reason"] == "event_at_or_after_renewal_target"
    assert result["deadline_boundary"] == ("event_mono < renewal_target_deadline_mono")
    assert key not in scheduler._continuum_hard_retention
    assert pool.get_hard_kv_leases() == ()


def test_dependency_wait_on_time_event_processed_after_deadline_is_late():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    acquired_at = time.monotonic() - 0.100
    dependency_deadline = acquired_at + 0.050
    params = _hard_params(
        ttl_ms=5000.0,
        logical_ttl_ms=1000.0,
        event_time_enabled=True,
        dependency_wait_class="fanout_join_pending",
        dependency_wait_deadline_mono=dependency_deadline,
    )
    source = _request("deadline-processing-source", params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=5000.0,
        now=acquired_at,
    )
    key, _ = _hard_retention(scheduler, source, params, lease)

    result = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "critical_pending",
        dependency_deadline - 0.001,
        1.0,
    )

    assert result["status"] == "late"
    assert result["late_reason"] == "scheduler_at_or_after_renewal_target"
    assert key not in scheduler._continuum_hard_retention
    assert pool.get_hard_kv_leases() == ()


def test_hard_retention_snapshot_exposes_dependency_records():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    acquired_at = time.monotonic()
    dependency_deadline = acquired_at + 1.0
    params = _hard_params(
        ttl_ms=2000.0,
        logical_ttl_ms=1500.0,
        dependency_wait_class="fanout_join_pending",
        dependency_wait_deadline_mono=dependency_deadline,
    )
    source = _request("snapshot-source", params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=2000.0,
        now=acquired_at,
    )
    _hard_retention(scheduler, source, params, lease)

    snapshot = scheduler._hard_retention_snapshot()

    assert snapshot["active_retention_pointers"] == 1
    assert snapshot["active_leases"] == 1
    assert [record["lease_id"] for record in snapshot["active_retention_records"]] == [
        lease.lease_id
    ]
    record = snapshot["active_retention_records"][0]
    assert record["source_request_id"] == source.request_id
    assert record["dependency_wait_class"] == "fanout_join_pending"
    assert record["dependency_wait_deadline_mono"] == dependency_deadline
    assert record["original_logical_deadline_mono"] == pytest.approx(
        acquired_at + 1.500
    )
    assert record["physical_deadline_mono"] == lease.deadline


def test_critical_pending_latch_is_confirmed_by_child_arrival():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    params = _hard_params(
        ttl_ms=250.0,
        logical_ttl_ms=20.0,
        event_time_enabled=True,
        critical_path_weight=1.0,
    )
    source = _request("critical-latch-source", params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    acquired_at = time.monotonic() - 0.200
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=acquired_at,
    )
    _, record = _hard_retention(scheduler, source, params, lease)
    critical_event_mono = acquired_at + 0.005
    critical = scheduler.update_continuation_lease_state(
        "p0b1-run",
        "p0b1",
        "workflow-a",
        1,
        "critical_pending",
        critical_event_mono,
        1.0,
    )
    child_params = _hard_params(
        turn_index=1,
        ttl_ms=250.0,
        logical_ttl_ms=20.0,
        event_time_enabled=True,
    )

    child_params["continuum_client_submit_mono"] = critical_event_mono - 0.001
    with pytest.raises(ValueError, match="precedes critical continuation state"):
        scheduler._hard_arrival_event_status(
            record,
            child_params,
            scheduler_arrival_mono=acquired_at + 0.110,
        )

    child_params["continuum_client_submit_mono"] = acquired_at + 0.100
    arrival = scheduler._hard_arrival_event_status(
        record,
        child_params,
        scheduler_arrival_mono=acquired_at + 0.110,
    )

    assert critical["status"] == "updated"
    assert record["continuation_state"] == "critical_pending"
    assert arrival["mode"] == "continuation_state_latch"
    assert arrival["eligible"] is True
    assert arrival["logical_lateness_ms"] == pytest.approx(80.0)

    pool.release_hard_kv_lease(
        lease.lease_id,
        reason="test_teardown",
        now=time.monotonic(),
    )


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"cpu_connector_enabled": True}, "excludes the CPU connector"),
        ({"arrival_claim_enabled": True}, "excludes soft arrival claims"),
        ({"ttl_ms": 0.0}, "positive ttl_ms"),
        ({"prompt_tokens": 8}, "full prompt block"),
        ({"trace_file": None}, "requires run_id, phase, and trace_file"),
    ],
)
def test_current_adapter_rejects_hard_scope_configuration_confounds(
    overrides,
    match,
):
    kwargs = {
        "program_id": "workflow-config",
        "program_order": 0,
        "turn_index": 0,
        "total_turns": 2,
        "tool_name": "search",
        "ttl_ms": 1000.0,
        "mode": "p0b1_hard",
        "prompt_tokens": 32,
        "trace_file": "/tmp/workflow-config.jsonl",
        "hard_lease_enabled": True,
        "run_id": "p0b1-run",
    }
    kwargs.update(overrides)

    with pytest.raises(ValueError, match=match):
        CurrentVLLMContinuumAdapter().build_kv_params(**kwargs)


def test_current_adapter_disables_protection_for_zero_ttl_and_last_turn():
    adapter = CurrentVLLMContinuumAdapter()
    common = {
        "program_id": "program-1",
        "program_order": 1,
        "tool_name": "shell",
        "mode": "adaptive_ttl",
        "prompt_tokens": 64,
    }

    zero = adapter.build_kv_params(
        **common,
        turn_index=0,
        total_turns=2,
        ttl_ms=0.0,
    )
    last = adapter.build_kv_params(
        **common,
        turn_index=1,
        total_turns=2,
        ttl_ms=100.0,
    )

    assert zero["kv_policy_intents"] == []
    assert last["kv_policy_intents"] == []
    assert zero["kv_segments"][0]["ttl_state"] == "ttl_invalid"
    assert last["continuum_last_turn"] is True


def test_current_adapter_combines_ttl_with_native_cpu_store():
    adapter = CurrentVLLMContinuumAdapter(block_size=16)

    params = adapter.build_kv_params(
        program_id="program-2",
        program_order=2,
        turn_index=0,
        total_turns=3,
        tool_name="search",
        ttl_ms=80.0,
        mode="adaptive_ttl_offload",
        prompt_tokens=70,
        trace_file="/tmp/continuum-native.jsonl",
        cpu_connector_enabled=True,
    )

    assert params["kv_policy_scope"] == "full"
    assert params["max_offload_tokens"] == 64
    assert params["evict_after_store_complete"] is False
    assert [intent["action"] for intent in params["kv_policy_intents"]] == [
        "keep_gpu_protected",
        "offload_request",
    ]


def test_current_adapter_program_priority_is_stable_fcfs_order():
    adapter = CurrentVLLMContinuumAdapter()

    assert [adapter.program_priority(order) for order in (4, 1, 3)] == [4, 1, 3]


def test_current_adapter_encodes_continuum_v6_priority_groups():
    adapter = CurrentVLLMContinuumAdapter()

    assert adapter.program_priority(7, returning_pinned=True) == -999_999_993
    assert adapter.program_priority(7, preempted=True) == -1_999_999_993
    with pytest.raises(ValueError, match="two priority groups"):
        adapter.program_priority(7, returning_pinned=True, preempted=True)


def test_current_adapter_builds_scoped_continuum_v6_metadata():
    adapter = CurrentVLLMContinuumAdapter()
    kwargs = {
        "program_id": "program-v6",
        "program_order": 7,
        "turn_index": 0,
        "total_turns": 2,
        "tool_name": "search",
        "ttl_ms": 1000.0,
        "mode": "continuum_v6",
        "prompt_tokens": 32,
        "arrival_claim_enabled": True,
        "arrival_claim_max_ms": 600000.0,
        "continuum_v6_mode_enabled": True,
    }

    params = adapter.build_kv_params(**kwargs)

    assert params["continuum_v6_mode_enabled"] is True
    assert params["continuum_arrival_claim_enabled"] is True
    assert params["continuum_program_priority_enabled"] is True
    with pytest.raises(ValueError, match="requires arrival claims"):
        adapter.build_kv_params(**{**kwargs, "arrival_claim_enabled": False})
    with pytest.raises(ValueError, match="excludes hard admission"):
        adapter.build_kv_params(
            **{
                **kwargs,
                "hard_admission_enabled": True,
                "trace_file": "/tmp/program-v6.jsonl",
                "run_id": "v6-run",
            }
        )


@pytest.mark.parametrize("candidate_queue_name", ("waiting", "skipped_waiting"))
def test_continuum_v6_pressure_releases_latest_program_owner(
    monkeypatch,
    candidate_queue_name,
):
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
    )
    adapter = CurrentVLLMContinuumAdapter()

    def source(name, order, block_hash):
        params = adapter.build_kv_params(
            program_id=name,
            program_order=order,
            turn_index=0,
            total_turns=2,
            tool_name="search",
            ttl_ms=10000.0,
            mode="continuum_v6",
            prompt_tokens=16,
            arrival_claim_enabled=True,
            arrival_claim_max_ms=600000.0,
            continuum_v6_mode_enabled=True,
        )
        request = _request(f"{name}-turn-0", params, num_blocks=1)
        request.block_hashes = [BlockHash(block_hash)]
        return request

    source_early = source("program-early", 1, b"early")
    source_late = source("program-late", 2, b"late")
    (block_early,) = _cache_request_blocks(pool, source_early, 1)
    (block_late,) = _cache_request_blocks(pool, source_late, 1)
    pool.refresh_ttl_protection(source_early, ([block_early],))
    pool.refresh_ttl_protection(source_late, ([block_late],))
    pool.free_blocks([block_early, block_late])
    (late_protection,) = tuple(
        protection
        for protection in pool.get_ttl_protections()
        if protection.owner_snapshot.request_id == source_late.request_id
    )

    scheduler = _bare_scheduler(pool)
    _use_priority_queues(scheduler)
    scheduler.running = []
    scheduler.requests = {}
    scheduler.is_encoder_decoder = False
    scheduler.use_eagle = False
    scheduler.num_lookahead_tokens = 0
    scheduler.lora_config = None
    scheduler.fork_fanout_reserved_blocks = []
    scheduler._continuum_schedule_decision_time = time.monotonic()
    scheduler._continuum_program_retention = {
            "program-early": {
                "owner_request_id": source_early.request_id,
                "program_order": 1,
                "start_mono": 1.0,
                "deadline_mono": float("inf"),
                "block_count": 1,
                "continuum_v6_mode_enabled": True,
            },
            "program-late": {
                "owner_request_id": source_late.request_id,
                "program_order": 2,
                "start_mono": 2.0,
                "deadline_mono": float("inf"),
                "block_count": 1,
                "continuum_v6_mode_enabled": True,
            },
    }
    monkeypatch.setattr(
        scheduler,
        "_continuum_v6_required_free_blocks",
        lambda **_: 2,
    )
    candidate = _request(
        "candidate",
        adapter.build_kv_params(
            program_id="candidate-program",
            program_order=0,
            turn_index=0,
            total_turns=2,
            tool_name="search",
            ttl_ms=1000.0,
            mode="continuum_v6",
            prompt_tokens=16,
            arrival_claim_enabled=True,
            arrival_claim_max_ms=600000.0,
            continuum_v6_mode_enabled=True,
        ),
        num_blocks=1,
    )
    scheduler.requests[candidate.request_id] = candidate
    candidate_queue = getattr(scheduler, candidate_queue_name)
    candidate_queue.add_request(candidate)
    assert scheduler._select_waiting_queue_for_scheduling() is candidate_queue

    scheduler._continuum_v6_resolve_pressure(
        request=candidate,
        request_queue=candidate_queue,
        new_computed_blocks=KVCacheBlocks(([],)),
        num_new_local_computed_tokens=0,
        num_new_tokens=1,
        effective_lookahead_tokens=0,
        num_external_computed_tokens=0,
        num_encoder_tokens=0,
        load_kv_async=False,
        full_sequence_must_fit=False,
        reserved_blocks=0,
        has_scheduled_reqs=False,
        token_budget=64,
    )

    active_owners = {
        protection.owner_snapshot.request_id
        for protection in pool.get_ttl_protections()
    }
    assert active_owners == {source_early.request_id}
    assert pool.ttl_retention_stats["owner_released_protections"] == 1
    snapshot = scheduler._continuum_v6_snapshot()
    assert snapshot["continuum_v6_pressure_actions_buffered"] == 1
    assert snapshot["continuum_v6_pressure_actions_drained"] == 0
    (action,) = scheduler.take_continuum_v6_pressure_actions()
    assert action.action_id == "continuum-v6-pressure-action:1"
    assert action.action == "release_soft_ttl_owner"
    assert action.reason == "continuum_v6_deadlock_victim"
    assert action.target_request_id == candidate.request_id
    assert action.target_program_id == "candidate-program"
    assert action.required_free_blocks == 2
    assert action.available_blocks_after - action.available_blocks_before == 1
    assert action.released_owner_request_id == source_late.request_id
    assert action.released_owner_program_id == "program-late"
    assert action.released_protection_count == 1
    assert action.capacity_gain_blocks == 1
    assert action.victims == (
        ContinuumV6PressureVictim(
            physical_slot=late_protection.physical_slot,
            allocation_generation=late_protection.allocation_generation,
            logical_block_id=late_protection.logical_block_id,
        ),
    )
    assert scheduler.take_continuum_v6_pressure_actions() == ()
    assert scheduler._continuum_v6_snapshot() == {
        "continuum_v6_requests": 0,
        "continuum_v6_priority_arrivals": 0,
        "continuum_v6_preempted_priority_events": 0,
        "continuum_v6_pressure_checks": 1,
        "continuum_v6_pressure_events": 1,
        "continuum_v6_pressure_victims": 1,
        "continuum_v6_pressure_released_protections": 1,
        "continuum_v6_pressure_capacity_blocks": 1,
        "continuum_v6_pressure_unresolved_events": 0,
        "continuum_v6_pressure_actions_dropped": 0,
        "continuum_v6_pressure_actions_drained": 1,
        "continuum_v6_pressure_actions_buffered": 0,
        "continuum_v6_pressure_action_limit": 16384,
    }


@pytest.mark.parametrize("selected_queue_name", ("waiting", "skipped_waiting"))
def test_continuum_v6_pressure_requires_selected_priority_queue(
    monkeypatch,
    selected_queue_name,
):
    class ComparableRequest(SimpleNamespace):
        def __lt__(self, other):
            return (
                self.priority,
                self.arrival_time,
                self.request_id,
                id(self),
            ) < (
                other.priority,
                other.arrival_time,
                other.request_id,
                id(other),
            )

    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
    )
    adapter = CurrentVLLMContinuumAdapter()
    scheduler = _bare_scheduler(pool)
    _use_priority_queues(scheduler)
    scheduler.running = []
    scheduler.is_encoder_decoder = False
    scheduler.use_eagle = False
    scheduler.num_lookahead_tokens = 0
    scheduler.lora_config = None
    scheduler.fork_fanout_reserved_blocks = []
    scheduler._continuum_schedule_decision_time = time.monotonic()
    params = adapter.build_kv_params(
        program_id="selected-program",
        program_order=0,
        turn_index=0,
        total_turns=2,
        tool_name="search",
        ttl_ms=1000.0,
        mode="continuum_v6",
        prompt_tokens=16,
        arrival_claim_enabled=True,
        arrival_claim_max_ms=600000.0,
        continuum_v6_mode_enabled=True,
    )

    def comparable_request(request_id, priority):
        request = _request(request_id, params, num_blocks=1)
        return ComparableRequest(
            **{
                **vars(request),
                "priority": priority,
                "arrival_time": float(priority),
            }
        )

    selected = comparable_request("selected", 0)
    losing = comparable_request("losing", 1)
    selected_queue = getattr(scheduler, selected_queue_name)
    losing_queue = (
        scheduler.skipped_waiting
        if selected_queue is scheduler.waiting
        else scheduler.waiting
    )
    selected_queue.add_request(selected)
    losing_queue.add_request(losing)
    scheduler.requests = {
        selected.request_id: selected,
        losing.request_id: losing,
    }
    monkeypatch.setattr(
        scheduler,
        "_continuum_v6_required_free_blocks",
        lambda **_: 0,
    )

    def resolve(request, request_queue):
        scheduler._continuum_v6_resolve_pressure(
            request=request,
            request_queue=request_queue,
            new_computed_blocks=KVCacheBlocks(([],)),
            num_new_local_computed_tokens=0,
            num_new_tokens=1,
            effective_lookahead_tokens=0,
            num_external_computed_tokens=0,
            num_encoder_tokens=0,
            load_kv_async=False,
            full_sequence_must_fit=False,
            reserved_blocks=0,
            has_scheduled_reqs=False,
            token_budget=64,
        )

    assert scheduler._select_waiting_queue_for_scheduling() is selected_queue
    with pytest.raises(RuntimeError, match="not the selected queue head"):
        resolve(losing, losing_queue)
    assert scheduler.take_continuum_v6_pressure_actions() == ()
    assert pool.ttl_retention_stats["owner_released_protections"] == 0

    resolve(selected, selected_queue)

    snapshot = scheduler._continuum_v6_snapshot()
    assert snapshot["continuum_v6_pressure_checks"] == 1
    assert snapshot["continuum_v6_pressure_events"] == 0
    assert snapshot["continuum_v6_pressure_victims"] == 0
    assert scheduler.take_continuum_v6_pressure_actions() == ()


def test_continuum_v6_unresolved_pressure_defers_to_allocator(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
    )
    adapter = CurrentVLLMContinuumAdapter()
    scheduler = _bare_scheduler(pool)
    _use_priority_queues(scheduler)
    scheduler.running = []
    scheduler.is_encoder_decoder = False
    scheduler.use_eagle = False
    scheduler.num_lookahead_tokens = 0
    scheduler.lora_config = None
    scheduler.fork_fanout_reserved_blocks = []
    scheduler._continuum_schedule_decision_time = time.monotonic()
    params = adapter.build_kv_params(
        program_id="waiting-program",
        program_order=0,
        turn_index=0,
        total_turns=2,
        tool_name="search",
        ttl_ms=1000.0,
        mode="continuum_v6",
        prompt_tokens=16,
        arrival_claim_enabled=True,
        arrival_claim_max_ms=600000.0,
        continuum_v6_mode_enabled=True,
    )
    candidate = _request("waiting-candidate", params, num_blocks=1)
    scheduler.requests = {candidate.request_id: candidate}
    scheduler.waiting.add_request(candidate)
    monkeypatch.setattr(
        scheduler,
        "_continuum_v6_required_free_blocks",
        lambda **_: 2,
    )
    monkeypatch.setattr(
        scheduler,
        "_continuum_v6_free_capacity",
        lambda **_: ({0, 1}, (), 1),
    )

    probe = scheduler._before_waiting_kv_allocation(
        request=candidate,
        request_queue=scheduler.waiting,
        new_computed_blocks=KVCacheBlocks(([],)),
        num_new_local_computed_tokens=0,
        num_new_tokens=1,
        effective_lookahead_tokens=0,
        num_external_computed_tokens=0,
        num_encoder_tokens=0,
        load_kv_async=False,
        full_sequence_must_fit=False,
        reserved_blocks=0,
        has_scheduled_reqs=False,
        token_budget=64,
    )

    assert probe is None
    snapshot = scheduler._continuum_v6_snapshot()
    assert snapshot["continuum_v6_pressure_checks"] == 1
    assert snapshot["continuum_v6_pressure_events"] == 1
    assert snapshot["continuum_v6_pressure_unresolved_events"] == 1
    assert snapshot["continuum_v6_pressure_victims"] == 0
    assert scheduler.take_continuum_v6_pressure_actions() == ()


def test_continuum_v6_pressure_action_snapshot_is_bounded_and_drained(
    monkeypatch,
):
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool, v6_pressure_action_limit=1)
    victim = ContinuumV6PressureVictim(
        physical_slot=1,
        allocation_generation=3,
        logical_block_id=4,
    )
    first = ContinuumV6PressureAction(
        action_id="continuum-v6-pressure-action:1",
        action="release_soft_ttl_owner",
        reason="continuum_v6_deadlock_victim",
        decision_time=10.0,
        target_request_id="target-1",
        target_program_id="target-program-1",
        required_free_blocks=2,
        available_blocks_before=1,
        available_blocks_after=2,
        released_owner_request_id="owner-1",
        released_owner_program_id="owner-program-1",
        released_protection_count=1,
        capacity_gain_blocks=1,
        victims=(victim,),
    )
    second = replace(
        first,
        action_id="continuum-v6-pressure-action:2",
        target_request_id="target-2",
    )
    scheduler._record_continuum_v6_pressure_action(first)
    scheduler._record_continuum_v6_pressure_action(second)
    monkeypatch.setattr(
        Scheduler,
        "get_kv_cache_snapshot",
        lambda self: {"base": True},
    )

    snapshot = scheduler.get_kv_cache_snapshot()

    assert snapshot["base"] is True
    (payload,) = snapshot["continuum_v6_pressure_actions"]
    assert payload["action_id"] == "continuum-v6-pressure-action:2"
    assert payload["target_request_id"] == "target-2"
    assert payload["victims"] == (
        {
            "physical_slot": 1,
            "allocation_generation": 3,
            "logical_block_id": 4,
        },
    )
    assert (
        snapshot["continuum_v6_snapshot"]["continuum_v6_pressure_actions_dropped"] == 1
    )
    assert (
        snapshot["continuum_v6_snapshot"]["continuum_v6_pressure_actions_drained"] == 1
    )
    assert (
        snapshot["continuum_v6_snapshot"]["continuum_v6_pressure_actions_buffered"] == 0
    )
    assert snapshot["continuum_v6_snapshot"]["continuum_v6_pressure_action_limit"] == 1
    assert scheduler.take_continuum_v6_pressure_actions() == ()


def test_current_scheduler_classifies_reuse_expiry_and_pressure_release():
    scheduler = CurrentVLLMContinuumScheduler.__new__(CurrentVLLMContinuumScheduler)
    scheduler.continuum_stats = {
        "reuse_unpins": 0,
        "expired_unpins": 0,
        "forced_unpins": 0,
        "pinned_block_ms": 0.0,
        "reuse_pinned_block_ms": 0.0,
        "expired_pinned_block_ms": 0.0,
        "forced_pinned_block_ms": 0.0,
    }
    prior = {
        "start_mono": 10.0,
        "deadline_mono": 10.1,
        "block_count": 2,
        "retained_tokens": 32,
        "turn_index": 0,
    }

    reused, _ = scheduler._settle_prior_retention(
        prior,
        arrival_mono=10.05,
        initial_cached_tokens=16,
    )
    expired, _ = scheduler._settle_prior_retention(
        prior,
        arrival_mono=10.2,
        initial_cached_tokens=0,
    )
    forced, _ = scheduler._settle_prior_retention(
        prior,
        arrival_mono=10.05,
        initial_cached_tokens=0,
    )

    assert (reused, expired, forced) == ("reused", "expired", "forced")
    assert scheduler.continuum_stats["reuse_unpins"] == 1
    assert scheduler.continuum_stats["expired_unpins"] == 1
    assert scheduler.continuum_stats["forced_unpins"] == 1


def test_current_scheduler_claims_and_releases_on_time_arrival():
    calls = []

    class Pool:
        def claim_ttl_protections_for_arrival(self, owner, **kwargs):
            calls.append(("claim", owner, kwargs))
            return 3

        def release_ttl_arrival_claim(self, owner, **kwargs):
            calls.append(("release", owner, kwargs))
            return 3

    scheduler = CurrentVLLMContinuumScheduler.__new__(CurrentVLLMContinuumScheduler)
    scheduler.kv_cache_manager = type("Manager", (), {"block_pool": Pool()})()
    prior = {"owner_request_id": "parent-1"}
    params = {
        "continuum_turn_index": 1,
        "continuum_arrival_claim_enabled": True,
        "continuum_arrival_claim_max_ms": 500.0,
    }

    claimed = scheduler._claim_prior_on_arrival(params=params, prior=prior, now=10.0)
    released = scheduler._release_arrival_claim(
        {"arrival_claimed_blocks": claimed, "prior_retention": prior},
        reason="arrival_admitted",
        now=10.3,
    )

    assert (claimed, released) == (3, 3)
    assert calls == [
        ("claim", "parent-1", {"max_hold_ms": 500.0, "now": 10.0}),
        (
            "release",
            "parent-1",
            {"reason": "arrival_admitted", "now": 10.3},
        ),
    ]


def test_hard_source_completion_acquires_before_base_detach_and_is_idempotent(
    monkeypatch,
):
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-source",
    )
    params = _hard_params()
    source = _request("source-a", params)
    source.status = RequestStatus.FINISHED_STOPPED
    blocks = _cache_request_blocks(pool, source)
    scheduler = _bare_scheduler(pool, {source.request_id: blocks})
    calls = []

    def base_free(self, request, delay_free_blocks=False):
        calls.append(("base_free", [block.ref_cnt for block in blocks]))
        pool.free_blocks(reversed(blocks))
        return {"base_free": True}

    monkeypatch.setattr(Scheduler, "_free_request", base_free)

    payload = scheduler._free_request(source)
    repeated = scheduler._free_request(source)

    assert calls == [("base_free", [2, 2])]
    assert [block.ref_cnt for block in blocks] == [1, 1]
    assert len(pool.get_hard_kv_leases()) == 1
    assert len(scheduler._continuum_hard_retention) == 1
    assert pool.get_ttl_retention_snapshot()["active_protections"] == 0
    assert payload["continuum_hard_lease_id"] is not None
    assert repeated == payload
    scheduler._release_all_continuum_hard_leases(
        reason="test_teardown",
        now=time.monotonic(),
    )
    assert pool.get_hard_kv_leases() == ()
    assert pool._hard_kv_lease_terminal_event_reservations == 0


def test_hard_source_base_free_failure_rolls_back_exact_new_lease(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-base-failure",
    )
    source = _request(
        "source-base-failure",
        _hard_params(prompt_tokens=16),
        num_blocks=1,
    )
    source.status = RequestStatus.FINISHED_STOPPED
    (block,) = _cache_request_blocks(pool, source, 1)
    scheduler = _bare_scheduler(pool, {source.request_id: [block]})

    def fail_base_free(self, request, delay_free_blocks=False):
        raise RuntimeError("base free failed")

    monkeypatch.setattr(Scheduler, "_free_request", fail_base_free)

    with pytest.raises(RuntimeError, match="base free failed"):
        scheduler._free_request(source)

    assert block.ref_cnt == 1
    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_hard_retention == {}
    assert pool._hard_kv_lease_terminal_event_reservations == 0
    assert scheduler.get_continuum_hard_scientific_status()["valid"] is True


def test_soft_overlap_fails_before_hard_mutation_and_base_free_continues(
    monkeypatch,
):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-soft-overlap",
    )
    source = _request(
        "source-soft-overlap",
        _hard_params(prompt_tokens=16),
        num_blocks=1,
    )
    source.status = RequestStatus.FINISHED_STOPPED
    (block,) = _cache_request_blocks(pool, source, 1)
    generation = pool.allocation_generations[block.block_id]
    pool._ttl_protections[("test",)] = SimpleNamespace(
        physical_slot=block.block_id,
        allocation_generation=generation,
        deadline=None,
        content_handle=next(iter(pool._current_block_hashes(block))),
    )
    scheduler = _bare_scheduler(pool, {source.request_id: [block]})
    base_calls = []

    def base_free(self, request, delay_free_blocks=False):
        base_calls.append(request.request_id)
        pool.free_blocks([block])
        return {"base_free": True}

    monkeypatch.setattr(Scheduler, "_free_request", base_free)
    issued_before = pool._hard_kv_lease_issued_through

    payload = scheduler._free_request(source)

    assert base_calls == [source.request_id]
    assert block.ref_cnt == 0
    assert pool._hard_kv_lease_issued_through == issued_before
    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_hard_retention == {}
    assert scheduler.take_continuum_hard_lease_events() == ()
    assert payload["continuum_hard_lease_id"] is None
    assert payload["continuum_hard_scientific_status"]["valid"] is False
    pool._ttl_protections.clear()


@pytest.mark.parametrize(
    "status, eligible",
    [
        (RequestStatus.FINISHED_STOPPED, True),
        (RequestStatus.FINISHED_LENGTH_CAPPED, True),
        (RequestStatus.FINISHED_REPETITION, True),
        (RequestStatus.FINISHED_ABORTED, False),
        (RequestStatus.FINISHED_IGNORED, False),
        (RequestStatus.FINISHED_ERROR, False),
    ],
)
def test_hard_completion_eligibility_uses_explicit_status_allowlist(
    status,
    eligible,
):
    scheduler = _bare_scheduler(
        BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    )
    request = _request("status-source", _hard_params())
    request.status = status

    assert (
        scheduler._hard_completion_is_eligible(
            request,
            request.kv_transfer_params,
        )
        is eligible
    )

    last_params = _hard_params(turn_index=1, total_turns=2)
    request.kv_transfer_params = last_params
    request.status = RequestStatus.FINISHED_STOPPED
    assert scheduler._hard_completion_is_eligible(request, last_params) is False


def test_hard_arrival_add_failure_releases_exact_renewed_parent(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-add-failure",
    )
    source_params = _hard_params()
    source = _request("source-failure", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _hard_retention(scheduler, source, source_params, lease)
    child = _request(
        "child-failure",
        _hard_params(turn_index=1, total_turns=2),
        num_blocks=1,
    )

    def fail_add(self, request):
        raise RuntimeError("base add failed")

    monkeypatch.setattr(Scheduler, "add_request", fail_add)

    with pytest.raises(RuntimeError, match="base add failed"):
        scheduler.add_request(child)

    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_hard_retention == {}
    assert scheduler._continuum_request_state == {}
    assert pool._hard_kv_lease_terminal_event_reservations == 0
    terminal = [
        event
        for event in scheduler.take_continuum_hard_lease_events()
        if event.event_type == "terminal"
    ]
    assert [event.reason for event in terminal] == ["arrival_add_failed"]


def test_hard_pre_admission_cancel_releases_parent_once(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-cancel",
    )
    source_params = _hard_params()
    source = _request("source-cancel", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _hard_retention(scheduler, source, source_params, lease)
    child = _request(
        "child-cancel",
        _hard_params(turn_index=1, total_turns=2),
        num_blocks=1,
    )

    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)
    monkeypatch.setattr(
        Scheduler,
        "_free_request",
        lambda self, request, delay_free_blocks=False: {"base_free": True},
    )

    scheduler.add_request(child)
    child.status = RequestStatus.FINISHED_ABORTED
    payload = scheduler._free_request(child)
    repeated = scheduler._free_request(child)

    assert payload["continuum_prior_hard_released"] is True
    assert repeated == payload
    assert pool.get_hard_kv_leases() == ()
    assert pool._hard_kv_lease_terminal_event_reservations == 0
    terminal = [
        event
        for event in scheduler.take_continuum_hard_lease_events()
        if event.event_type == "terminal"
    ]
    assert [event.reason for event in terminal] == [
        "continuation_finished_before_admission"
    ]


def test_hard_returning_request_can_inherit_continuum_priority(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-priority",
    )
    source_params = _hard_params(program_order=7, prompt_tokens=16)
    source_params["continuum_program_priority_enabled"] = True
    source = _request("source-priority", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _use_priority_queues(scheduler)
    _hard_retention(scheduler, source, source_params, lease)
    child_params = _hard_params(
        program_order=7,
        turn_index=1,
        total_turns=2,
        prompt_tokens=16,
    )
    child_params["continuum_program_priority_enabled"] = True
    child = _request("child-priority", child_params, num_blocks=1)
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)

    scheduler.add_request(child)

    assert child.priority == -999_999_993
    assert scheduler.continuum_stats["continuum_priority_arrivals"] == 1
    assert scheduler.continuum_stats["continuum_v6_priority_arrivals"] == 0
    scheduler._release_all_continuum_hard_leases(
        reason="test_teardown",
        now=time.monotonic(),
    )


def test_hard_prior_lookup_rejects_wrong_turn_without_consuming_parent():
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-lineage",
    )
    source_params = _hard_params()
    source = _request("source-lineage", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    correct_key, record = _hard_retention(
        scheduler,
        source,
        source_params,
        lease,
    )

    wrong_key, wrong_prior = scheduler._hard_prior_for_arrival(
        _hard_params(turn_index=2, total_turns=3)
    )
    observed_key, observed_prior = scheduler._hard_prior_for_arrival(
        _hard_params(turn_index=1, total_turns=3)
    )

    assert wrong_prior is None
    assert wrong_key != correct_key
    assert scheduler._continuum_hard_retention[correct_key] is record
    assert observed_key == correct_key
    assert observed_prior is record
    pool.release_hard_kv_lease(
        lease.lease_id,
        reason="test_teardown",
        now=time.monotonic(),
    )


def test_hard_release_isolates_two_workflows_sharing_one_generation():
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-shared",
    )
    source_a = _request("source-shared-a", _hard_params(), num_blocks=1)
    (block,) = _cache_request_blocks(pool, source_a, 1)
    lease_a = pool.acquire_hard_kv_lease(
        source_a.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    lease_b = pool.acquire_hard_kv_lease(
        "source-shared-b",
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    state_a = {
        "hard_prior_lease_id": lease_a.lease_id,
        "hard_prior_released": False,
    }

    assert scheduler._release_hard_prior(
        state_a,
        reason="workflow_a_admitted",
        now=time.monotonic(),
    )
    assert state_a["hard_prior_lease_id"] is None
    assert state_a["hard_prior_released"] is True
    assert [lease.lease_id for lease in pool.get_hard_kv_leases()] == [lease_b.lease_id]
    assert block.ref_cnt == 1
    pool.release_hard_kv_lease(
        lease_b.lease_id,
        reason="test_teardown",
        now=time.monotonic(),
    )


def test_hard_retention_cap_fails_before_new_lease_acquisition():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool, hard_retention_limit=1)
    key = ("run", "phase", "workflow-a", 1)
    scheduler._continuum_hard_retention[key] = {"lease_id": "sentinel"}
    issued_before = pool._hard_kv_lease_issued_through

    with pytest.raises(RuntimeError, match="retention map limit"):
        scheduler._preflight_hard_retention_insert(("run", "phase", "workflow-b", 1))

    assert pool._hard_kv_lease_issued_through == issued_before
    assert len(scheduler._continuum_hard_retention) == 1


def test_hard_arrival_at_deadline_expires_before_prior_lookup(
    monkeypatch,
):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-deadline",
    )
    source_params = _hard_params(ttl_ms=100.0)
    source = _request("source-deadline", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=100.0,
        now=10.0,
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _hard_retention(scheduler, source, source_params, lease)
    child = _request(
        "child-deadline",
        _hard_params(turn_index=1, total_turns=2),
        num_blocks=1,
    )
    monkeypatch.setattr(
        "offload.integrations.vllm_current_continuum.time.monotonic",
        lambda: lease.deadline,
    )
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)

    scheduler.add_request(child)

    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_hard_retention == {}
    state = scheduler._continuum_request_state[child.request_id]
    assert state["hard_prior_lease_id"] is None
    assert scheduler.continuum_stats["hard_expired_leases"] == 1
    assert pool._hard_kv_lease_terminal_event_reservations == 0


def test_duplicate_child_add_does_not_renew_parent_twice(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-duplicate-add",
    )
    source_params = _hard_params()
    source = _request("source-duplicate", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _hard_retention(scheduler, source, source_params, lease)
    child = _request(
        "child-duplicate",
        _hard_params(turn_index=1, total_turns=2),
        num_blocks=1,
    )
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)

    scheduler.add_request(child)
    deadline_after_first = pool.get_hard_kv_leases()[0].deadline
    with pytest.raises(ValueError, match="duplicate Continuum request ID"):
        scheduler.add_request(child)

    assert pool.get_hard_kv_leases()[0].deadline == deadline_after_first
    renewed_events = [
        event for event in pool._hard_kv_lease_events if event.event_type == "renewed"
    ]
    assert len(renewed_events) == 1
    scheduler._release_all_continuum_hard_leases(
        reason="test_teardown",
        now=time.monotonic(),
    )


def test_deferred_free_expiry_then_detach_conserves_references(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-deferred",
    )
    params = _hard_params(ttl_ms=100.0, prompt_tokens=16)
    source = _request("source-deferred", params, num_blocks=1)
    source.status = RequestStatus.FINISHED_STOPPED
    (block,) = _cache_request_blocks(pool, source, 1)
    scheduler = _bare_scheduler(pool, {source.request_id: [block]})

    def deferred_base_free(self, request, delay_free_blocks=False):
        assert delay_free_blocks is True
        return {"deferred": True}

    monkeypatch.setattr(Scheduler, "_free_request", deferred_base_free)

    payload = scheduler._free_request(source, delay_free_blocks=True)
    (lease,) = pool.get_hard_kv_leases()
    assert lease.lease_id == payload["continuum_hard_lease_id"]
    assert block.ref_cnt == 2
    assert (
        pool.get_hard_kv_lease_counterfactual(
            [lease.lease_id]
        ).marginal_reclaimable_blocks
        == 0
    )

    expired = pool.expire_hard_kv_leases(lease.deadline)
    assert expired is not None
    assert expired.marginal_reclaimable_blocks == 0
    assert block.ref_cnt == 1
    pool.free_blocks([block])
    assert block.ref_cnt == 0
    assert pool._hard_kv_lease_terminal_event_reservations == 0


@pytest.mark.parametrize(
    "mutation, match",
    [
        (
            lambda scheduler, request: setattr(scheduler, "connector", object()),
            "connectors",
        ),
        (
            lambda scheduler, request: setattr(request, "stream_prefill", True),
            "stream-prefill",
        ),
        (lambda scheduler, request: setattr(request, "resumable", True), "resumable"),
        (
            lambda scheduler, request: setattr(
                request, "has_encoder_inputs", lambda: True
            ),
            "encoder inputs",
        ),
    ],
)
def test_hard_scope_rejects_out_of_scope_request_before_acquire(
    mutation,
    match,
):
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool, bypass_scope=False)
    request = _request("scope-request", _hard_params(), num_blocks=1)
    mutation(scheduler, request)
    issued_before = pool._hard_kv_lease_issued_through

    with pytest.raises(RuntimeError, match=match):
        scheduler._validate_hard_lease_scope(request)

    assert pool._hard_kv_lease_issued_through == issued_before


def test_hard_reset_and_shutdown_close_active_leases_without_event_loss(
    monkeypatch,
):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-safety",
    )
    source = _request("source-safety", _hard_params(), num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    reset_lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    scheduler._continuum_hard_retention[("r", "p", "w", 1)] = {
        "lease_id": reset_lease.lease_id
    }
    monkeypatch.setattr(
        Scheduler,
        "reset_prefix_cache",
        lambda self, **kwargs: True,
    )
    monkeypatch.setattr(Scheduler, "shutdown", lambda self: None)

    assert scheduler.reset_prefix_cache() is True
    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_hard_retention == {}

    (reused,) = _cache_request_blocks(pool, source, 1)
    shutdown_lease = pool.acquire_hard_kv_lease(
        "source-shutdown",
        [reused],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([reused])
    scheduler._continuum_hard_retention[("r", "p", "w", 2)] = {
        "lease_id": shutdown_lease.lease_id
    }

    scheduler.shutdown()

    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_hard_retention == {}
    assert pool._hard_kv_lease_terminal_event_reservations == 0
    batch = scheduler.take_continuum_hard_lease_event_batch()
    events = batch.events
    terminal_reasons = {
        event.reason for event in events if event.event_type == "terminal"
    }
    assert terminal_reasons == {"prefix_cache_reset", "scheduler_shutdown"}
    assert {lease_id for lease_id, _ in batch.lease_groups} == {
        reset_lease.lease_id,
        shutdown_lease.lease_id,
    }
    assert tuple(event for _, group in batch.lease_groups for event in group) == events


def test_real_scheduler_hard_lifecycle_closes_after_successor_prefix_hit(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch)
    source, child = scheduler_utils.create_requests(
        2,
        num_tokens=32,
        max_tokens=1,
        same_prompt=True,
        block_size=16,
        req_ids=["real-source", "real-child"],
    )
    source.kv_transfer_params = _hard_params(
        program_id="real-workflow",
        turn_index=0,
        total_turns=2,
    )
    child.kv_transfer_params = _hard_params(
        program_id="real-workflow",
        turn_index=1,
        total_turns=2,
    )

    try:
        scheduler.add_request(source)
        source_output = scheduler.schedule()
        assert [request.req_id for request in source_output.scheduled_new_reqs] == [
            source.request_id
        ]
        source_blocks = tuple(
            scheduler.kv_cache_manager.coordinator.get_blocks(source.request_id)[0]
        )
        selected_source_blocks = source_blocks[:2]
        assert len(selected_source_blocks) == 2

        scheduler.finish_requests(
            source.request_id,
            RequestStatus.FINISHED_STOPPED,
        )

        (source_lease,) = scheduler.kv_cache_manager.block_pool.get_hard_kv_leases()
        assert [block.ref_cnt for block in selected_source_blocks] == [1, 1]
        assert scheduler._continuum_hard_retention
        assert scheduler.kv_cache_manager.block_pool._ttl_protections == {}
        source_deadline = source_lease.deadline

        scheduler.add_request(child)
        (renewed_lease,) = scheduler.kv_cache_manager.block_pool.get_hard_kv_leases()
        assert renewed_lease.lease_id == source_lease.lease_id
        assert renewed_lease.deadline >= source_deadline
        assert [block.ref_cnt for block in selected_source_blocks] == [1, 1]

        child_output = scheduler.schedule()
        assert [request.req_id for request in child_output.scheduled_new_reqs] == [
            child.request_id
        ]
        assert child_output.scheduled_new_reqs[0].num_computed_tokens > 0
        assert scheduler.kv_cache_manager.block_pool.get_hard_kv_leases() == ()
        assert any(block.ref_cnt > 0 for block in selected_source_blocks)
        child_state = scheduler._continuum_request_state[child.request_id]
        assert child_state["hard_prior_lease_id"] is None
        assert child_state["hard_prior_released"] is True

        scheduler.finish_requests(
            child.request_id,
            RequestStatus.FINISHED_STOPPED,
        )
        assert scheduler.kv_cache_manager.block_pool.get_hard_kv_leases() == ()
        assert (
            scheduler.kv_cache_manager.block_pool._hard_kv_lease_terminal_event_reservations
            == 0
        )
        batch = scheduler.take_continuum_hard_lease_event_batch()
        events = batch.events
        assert {event.workflow_id for event in events} == {"real-workflow"}
        assert [
            event.event_type
            for event in events
            if event.physical_slot == source_lease.blocks[0].physical_slot
        ] == ["acquired", "renewed", "terminal"]
        assert {event.reason for event in events if event.event_type == "terminal"} == {
            "arrival_admitted"
        }
        acquired = [event for event in events if event.event_type == "acquired"]
        assert acquired
        assert all(event.parent_event_id is None for event in acquired)
        acquisition_operations = {
            event.lease_id: event.operation_id for event in acquired
        }
        assert all(
            event.parent_event_id == acquisition_operations[event.lease_id]
            for event in events
            if event.event_type in {"renewed", "terminal"}
        )
        assert len(batch.lease_groups) == 1
        assert batch.lease_groups[0][0] == source_lease.lease_id
        assert batch.lease_groups[0][1] == events
        assert scheduler.get_continuum_hard_scientific_status() == {
            "valid": True,
            "policy_failure_count": 0,
            "first_failure": None,
        }
        assert scheduler.take_continuum_hard_lease_events() == ()
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("failure_mode", ["retention_cap", "event_capacity"])
def test_real_scheduler_hard_failure_cleans_complete_finish_batch(
    monkeypatch,
    failure_mode,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, num_blocks=8)
    sources = scheduler_utils.create_requests(
        2,
        num_tokens=16,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["failure-source-a", "failure-source-b"],
    )
    for index, source in enumerate(sources):
        source.kv_transfer_params = _hard_params(
            program_id=f"failure-workflow-{index}",
            prompt_tokens=16,
        )

    try:
        for source in sources:
            scheduler.add_request(source)
        output = scheduler.schedule()
        assert {request.req_id for request in output.scheduled_new_reqs} == {
            source.request_id for source in sources
        }
        source_blocks = {
            source.request_id: tuple(
                scheduler.kv_cache_manager.coordinator.get_blocks(source.request_id)[0]
            )
            for source in sources
        }
        if failure_mode == "retention_cap":
            scheduler._continuum_hard_retention_limit = 1
            scheduler._continuum_hard_retention[("held", "p", "w", 1)] = {
                "lease_id": "sentinel"
            }
            monkeypatch.setattr(
                scheduler,
                "_expire_continuum_hard_leases",
                lambda now: None,
            )
        else:
            scheduler.kv_cache_manager.block_pool._hard_kv_lease_event_limit = 1

        finished = scheduler.finish_requests(
            [source.request_id for source in sources],
            RequestStatus.FINISHED_STOPPED,
        )

        assert {request_id for request_id, _ in finished} == {
            source.request_id for source in sources
        }
        assert all(source.request_id not in scheduler.requests for source in sources)
        assert all(
            block.ref_cnt == 0 for blocks in source_blocks.values() for block in blocks
        )
        assert scheduler.kv_cache_manager.block_pool.get_hard_kv_leases() == ()
        assert scheduler.continuum_stats["hard_policy_failures"] == 2
        status = scheduler.get_continuum_hard_scientific_status()
        assert status["valid"] is False
        assert status["policy_failure_count"] == 2
        assert status["first_failure"]["stage"] == "source_retention_prepare"
    finally:
        scheduler.shutdown()


def test_real_scheduler_rejects_static_hard_scope_before_enqueue(monkeypatch):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=1, num_blocks=4)
    (source,) = scheduler_utils.create_requests(
        1,
        num_tokens=16,
        max_tokens=1,
        block_size=16,
        req_ids=["scope-source"],
    )
    source.kv_transfer_params = _hard_params(
        program_id="scope-workflow",
        prompt_tokens=16,
    )
    source.stream_prefill = True

    try:
        with pytest.raises(RuntimeError, match="stream-prefill"):
            scheduler.add_request(source)

        assert source.request_id not in scheduler.requests
        assert scheduler._continuum_request_state == {}
        assert scheduler._continuum_hard_retention == {}
        assert scheduler.kv_cache_manager.block_pool.get_hard_kv_leases() == ()
        assert scheduler.get_continuum_hard_scientific_status()["valid"] is True
    finally:
        scheduler.shutdown()


def test_real_scheduler_post_base_payload_failure_keeps_finish_batch_intact(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, num_blocks=8)
    sources = scheduler_utils.create_requests(
        2,
        num_tokens=16,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["payload-source-a", "payload-source-b"],
    )
    for index, source in enumerate(sources):
        source.kv_transfer_params = _hard_params(
            program_id=f"payload-workflow-{index}",
            prompt_tokens=16,
        )

    try:
        for source in sources:
            scheduler.add_request(source)
        output = scheduler.schedule()
        assert {request.req_id for request in output.scheduled_new_reqs} == {
            source.request_id for source in sources
        }
        source_blocks = {
            source.request_id: tuple(
                scheduler.kv_cache_manager.coordinator.get_blocks(source.request_id)[0]
            )
            for source in sources
        }
        pool = scheduler.kv_cache_manager.block_pool
        original_snapshot = pool.get_ttl_retention_snapshot
        snapshot_calls = 0

        def fail_first_snapshot():
            nonlocal snapshot_calls
            snapshot_calls += 1
            if snapshot_calls == 1:
                raise RuntimeError("post-base snapshot failed")
            return original_snapshot()

        monkeypatch.setattr(pool, "get_ttl_retention_snapshot", fail_first_snapshot)

        finished = scheduler.finish_requests(
            [source.request_id for source in sources],
            RequestStatus.FINISHED_STOPPED,
        )

        assert {request_id for request_id, _ in finished} == {
            source.request_id for source in sources
        }
        assert all(source.request_id not in scheduler.requests for source in sources)
        assert all(
            block.ref_cnt == 1 for blocks in source_blocks.values() for block in blocks
        )
        assert len(pool.get_hard_kv_leases()) == 2
        payload_complete = [
            source._continuum_hard_free_result.get(
                "continuum_hard_payload_complete", True
            )
            for source in sources
        ]
        assert payload_complete.count(False) == 1
        assert payload_complete.count(True) == 1
        status = scheduler.get_continuum_hard_scientific_status()
        assert status["valid"] is False
        assert status["policy_failure_count"] == 1
        assert status["first_failure"]["stage"] == "post_base_payload"
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("failure_mode", ["expiry", "release"])
def test_hard_prior_failure_preserves_exact_pointer_until_safety_barrier(
    monkeypatch,
    failure_mode,
):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch=f"adapter-prior-{failure_mode}",
    )
    source_params = _hard_params()
    source = _request(f"source-prior-{failure_mode}", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _hard_retention(scheduler, source, source_params, lease)
    child = _request(
        f"child-prior-{failure_mode}",
        _hard_params(turn_index=1, total_turns=2),
        num_blocks=1,
    )
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)
    monkeypatch.setattr(
        Scheduler,
        "_free_request",
        lambda self, request, delay_free_blocks=False: {"base_free": True},
    )
    monkeypatch.setattr(Scheduler, "shutdown", lambda self: None)
    scheduler.add_request(child)
    state = scheduler._continuum_request_state[child.request_id]
    assert state["hard_prior_lease_id"] == lease.lease_id

    if failure_mode == "expiry":
        original_expiry = scheduler._expire_continuum_hard_leases

        def fail_expiry(now):
            raise RuntimeError("expiry boundary failed")

        monkeypatch.setattr(scheduler, "_expire_continuum_hard_leases", fail_expiry)
    else:
        original_release = pool.release_hard_kv_lease

        def fail_release(*args, **kwargs):
            raise RuntimeError("prior release failed")

        monkeypatch.setattr(pool, "release_hard_kv_lease", fail_release)

    child.status = RequestStatus.FINISHED_ABORTED
    payload = scheduler._free_request(child)

    assert payload["base_free"] is True
    assert state["hard_prior_lease_id"] == lease.lease_id
    assert [active.lease_id for active in pool.get_hard_kv_leases()] == [lease.lease_id]
    assert scheduler.get_continuum_hard_scientific_status()["valid"] is False

    if failure_mode == "expiry":
        monkeypatch.setattr(scheduler, "_expire_continuum_hard_leases", original_expiry)
    else:
        monkeypatch.setattr(pool, "release_hard_kv_lease", original_release)
    scheduler.shutdown()

    assert pool.get_hard_kv_leases() == ()
    assert state["hard_prior_lease_id"] is None
    assert state["hard_prior_released"] is True
    assert scheduler._continuum_request_state == {}
    assert pool._hard_kv_lease_terminal_event_reservations == 0


def test_hard_add_rollback_failure_preserves_primary_error_and_pointer(
    monkeypatch,
):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-add-rollback-failure",
    )
    source_params = _hard_params()
    source = _request("source-add-rollback", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _hard_retention(scheduler, source, source_params, lease)
    child = _request(
        "child-add-rollback",
        _hard_params(turn_index=1, total_turns=2),
        num_blocks=1,
    )

    def fail_add(self, request):
        raise RuntimeError("primary base add failure")

    def fail_release(*args, **kwargs):
        raise RuntimeError("secondary parent release failure")

    monkeypatch.setattr(Scheduler, "add_request", fail_add)
    original_release = pool.release_hard_kv_lease
    monkeypatch.setattr(pool, "release_hard_kv_lease", fail_release)

    with pytest.raises(RuntimeError, match="primary base add failure"):
        scheduler.add_request(child)

    state = scheduler._continuum_request_state[child.request_id]
    assert state["hard_prior_lease_id"] == lease.lease_id
    assert pool.get_hard_kv_leases()[0].lease_id == lease.lease_id
    status = scheduler.get_continuum_hard_scientific_status()
    assert status["valid"] is False
    assert status["first_failure"]["stage"] == "arrival_add_rollback"

    monkeypatch.setattr(pool, "release_hard_kv_lease", original_release)
    scheduler._release_all_continuum_hard_leases(
        reason="test_teardown",
        now=time.monotonic(),
    )
    assert state["hard_prior_lease_id"] is None
    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_request_state == {}


def test_hard_admission_release_failure_returns_scheduler_output(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-admission-release-failure",
    )
    source_params = _hard_params()
    source = _request("source-admission-failure", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])
    scheduler = _bare_scheduler(pool)
    _hard_retention(scheduler, source, source_params, lease)
    child = _request(
        "child-admission-failure",
        _hard_params(turn_index=1, total_turns=2),
        num_blocks=1,
    )
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)
    scheduler.add_request(child)
    scheduler.requests = {child.request_id: child}
    scheduled = SimpleNamespace(req_id=child.request_id, num_computed_tokens=16)
    expected_output = SimpleNamespace(scheduled_new_reqs=[scheduled])
    monkeypatch.setattr(
        Scheduler,
        "schedule",
        lambda self, throttle_prefills=False: expected_output,
    )
    original_release = pool.release_hard_kv_lease

    def fail_release(*args, **kwargs):
        raise RuntimeError("admission parent release failed")

    monkeypatch.setattr(pool, "release_hard_kv_lease", fail_release)

    observed_output = scheduler.schedule()

    state = scheduler._continuum_request_state[child.request_id]
    assert observed_output is expected_output
    assert state["first_admission_seen"] is True
    assert state["hard_prior_lease_id"] == lease.lease_id
    status = scheduler.get_continuum_hard_scientific_status()
    assert status["valid"] is False
    assert status["first_failure"]["stage"] == "post_admission_release"

    monkeypatch.setattr(pool, "release_hard_kv_lease", original_release)
    scheduler.requests.clear()
    scheduler._release_all_continuum_hard_leases(
        reason="test_teardown",
        now=time.monotonic(),
    )
    assert scheduler._continuum_request_state == {}
    assert pool.get_hard_kv_leases() == ()


def test_positive_queue_wait_does_not_mark_pre_admission_kv_block(monkeypatch):
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    request = _request(
        "queue-wait-only",
        _hard_params(total_turns=1),
        num_blocks=1,
    )
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)
    monkeypatch.setattr(
        Scheduler,
        "_free_request",
        lambda self, request, delay_free_blocks=False: {"base_free": True},
    )
    scheduler.add_request(request)
    scheduler._continuum_arrivals[request.request_id] = time.monotonic() - 0.010
    scheduled = SimpleNamespace(
        req_id=request.request_id,
        num_computed_tokens=0,
    )
    monkeypatch.setattr(
        Scheduler,
        "schedule",
        lambda self, throttle_prefills=False: SimpleNamespace(
            scheduled_new_reqs=[scheduled]
        ),
    )

    scheduler.schedule()
    state = scheduler._continuum_request_state[request.request_id]

    assert state["queue_wait_ms"] > 0.0
    assert state["first_admission_seen"] is True
    assert state["kv_blocked_before_first_admission"] is False
    request.status = RequestStatus.FINISHED_STOPPED
    payload = scheduler._free_request(request)
    assert payload["continuum_queue_wait_ms"] > 0.0
    assert payload["continuum_kv_blocked_before_first_admission"] is False
    assert payload["continuum_scheduler_request_id"] == request.request_id


def test_real_kv_block_before_admission_is_reported_in_response(monkeypatch):
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    request = _request(
        "blocked-then-admitted",
        _hard_params(total_turns=1),
        num_blocks=1,
    )
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)
    monkeypatch.setattr(
        Scheduler,
        "_free_request",
        lambda self, request, delay_free_blocks=False: {"base_free": True},
    )
    scheduler.add_request(request)

    scheduler._after_waiting_kv_allocation(
        _allocation_probe(request.request_id, feasible_now=False),
        request=request,
        allocated=False,
        error=None,
    )
    state = scheduler._continuum_request_state[request.request_id]
    assert state["first_admission_seen"] is False
    assert state["kv_blocked_before_first_admission"] is True

    scheduler._after_waiting_kv_allocation(
        _allocation_probe(request.request_id, feasible_now=True),
        request=request,
        allocated=True,
        error=None,
    )
    observations = scheduler.take_continuum_hard_admission_observations()
    assert [observation.actual_outcome for observation in observations] == [
        "kv_blocked",
        "admitted",
    ]
    scheduled = SimpleNamespace(
        req_id=request.request_id,
        num_computed_tokens=0,
    )
    monkeypatch.setattr(
        Scheduler,
        "schedule",
        lambda self, throttle_prefills=False: SimpleNamespace(
            scheduled_new_reqs=[scheduled]
        ),
    )
    scheduler.schedule()

    assert state["first_admission_seen"] is True
    assert state["kv_blocked_before_first_admission"] is True
    request.status = RequestStatus.FINISHED_STOPPED
    payload = scheduler._free_request(request)
    assert payload["continuum_kv_blocked_before_first_admission"] is True
    assert payload["continuum_scheduler_request_id"] == request.request_id


def test_degraded_response_reports_exact_scheduler_request_id(monkeypatch):
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    request = _request(
        "degraded-response-id",
        _hard_params(total_turns=1),
        num_blocks=1,
    )
    monkeypatch.setattr(Scheduler, "add_request", lambda self, request: None)
    monkeypatch.setattr(
        Scheduler,
        "_free_request",
        lambda self, request, delay_free_blocks=False: {"base_free": True},
    )
    scheduler.add_request(request)
    request.status = RequestStatus.FINISHED_STOPPED

    def fail_snapshot():
        raise RuntimeError("response snapshot failed")

    monkeypatch.setattr(pool, "get_ttl_retention_snapshot", fail_snapshot)
    payload = scheduler._free_request(request)

    assert payload["continuum_hard_payload_complete"] is False
    assert payload["continuum_scheduler_request_id"] == request.request_id


def test_hard_source_prepare_rollback_failure_uses_recovery_registry(monkeypatch):
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-source-recovery",
    )
    source = _request(
        "source-recovery",
        _hard_params(prompt_tokens=16),
        num_blocks=1,
    )
    source.status = RequestStatus.FINISHED_STOPPED
    (block,) = _cache_request_blocks(pool, source, 1)
    scheduler = _bare_scheduler(pool, {source.request_id: [block]})

    def fail_record(*args, **kwargs):
        raise RuntimeError("retention record failed")

    def fail_release(*args, **kwargs):
        raise RuntimeError("source rollback failed")

    def base_free(self, request, delay_free_blocks=False):
        pool.free_blocks([block])
        return {"base_free": True}

    monkeypatch.setattr(scheduler, "_hard_retention_record", fail_record)
    original_release = pool.release_hard_kv_lease
    monkeypatch.setattr(pool, "release_hard_kv_lease", fail_release)
    monkeypatch.setattr(Scheduler, "_free_request", base_free)

    payload = scheduler._free_request(source)

    (active,) = pool.get_hard_kv_leases()
    assert payload["continuum_hard_lease_id"] is None
    assert scheduler._continuum_hard_retention == {}
    assert scheduler._continuum_hard_recovery_lease_ids == {active.lease_id}
    assert block.ref_cnt == 1
    assert scheduler.get_continuum_hard_scientific_status()["valid"] is False

    monkeypatch.setattr(pool, "release_hard_kv_lease", original_release)
    scheduler._release_all_continuum_hard_leases(
        reason="test_teardown",
        now=time.monotonic(),
    )
    assert pool.get_hard_kv_leases() == ()
    assert scheduler._continuum_hard_recovery_lease_ids == set()
    assert pool._hard_kv_lease_terminal_event_reservations == 0


@pytest.mark.parametrize("barrier", ["reset", "shutdown"])
def test_hard_safety_barrier_reconciles_active_and_terminal_child_handles(
    monkeypatch,
    barrier,
):
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch=f"adapter-barrier-{barrier}",
    )
    active_source = _request(f"active-{barrier}", _hard_params(), num_blocks=1)
    terminal_source = _request(f"terminal-{barrier}", _hard_params(), num_blocks=1)
    (active_block,) = _cache_request_blocks(pool, active_source, 1)
    (terminal_block,) = _cache_request_blocks(pool, terminal_source, 1)
    active_lease = pool.acquire_hard_kv_lease(
        active_source.request_id,
        [active_block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    terminal_lease = pool.acquire_hard_kv_lease(
        terminal_source.request_id,
        [terminal_block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([active_block, terminal_block])
    pool.release_hard_kv_lease(
        terminal_lease.lease_id,
        reason="preterminal",
        now=time.monotonic(),
    )
    scheduler = _bare_scheduler(pool)
    active_state = {
        "hard_prior_lease_id": active_lease.lease_id,
        "hard_prior_released": False,
    }
    terminal_state = {
        "hard_prior_lease_id": terminal_lease.lease_id,
        "hard_prior_released": False,
    }
    scheduler._continuum_request_state = {
        "active-child": active_state,
        "terminal-child": terminal_state,
    }
    monkeypatch.setattr(Scheduler, "reset_prefix_cache", lambda self, **kwargs: True)
    monkeypatch.setattr(Scheduler, "shutdown", lambda self: None)

    if barrier == "reset":
        assert scheduler.reset_prefix_cache() is True
    else:
        scheduler.shutdown()

    assert active_state["hard_prior_lease_id"] is None
    assert terminal_state["hard_prior_lease_id"] is None
    assert scheduler._continuum_request_state == {}
    assert pool.get_hard_kv_leases() == ()
    assert pool._hard_kv_lease_terminal_event_reservations == 0
    terminal_events = [
        event
        for event in scheduler.take_continuum_hard_lease_events()
        if event.event_type == "terminal"
    ]
    assert [event.lease_id for event in terminal_events].count(
        active_lease.lease_id
    ) == 1
    assert [event.lease_id for event in terminal_events].count(
        terminal_lease.lease_id
    ) == 1


def test_hard_event_batch_groups_interleaved_exact_lease_histories():
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=16,
        hard_kv_lease_epoch="adapter-interleaved-events",
    )
    source_a = _request("interleaved-a", _hard_params(), num_blocks=1)
    source_b = _request("interleaved-b", _hard_params(), num_blocks=1)
    (block_a,) = _cache_request_blocks(pool, source_a, 1)
    (block_b,) = _cache_request_blocks(pool, source_b, 1)
    acquired_at = time.monotonic()
    lease_a = pool.acquire_hard_kv_lease(
        source_a.request_id,
        [block_a],
        max_hold_ms=10000.0,
        now=acquired_at,
    )
    lease_b = pool.acquire_hard_kv_lease(
        source_b.request_id,
        [block_b],
        max_hold_ms=10000.0,
        now=acquired_at,
    )
    pool.free_blocks([block_a, block_b])
    renewed_at = time.monotonic()
    pool.renew_hard_kv_leases_for_owner(
        source_a.request_id,
        max_hold_ms=10000.0,
        now=renewed_at,
    )
    pool.renew_hard_kv_leases_for_owner(
        source_b.request_id,
        max_hold_ms=10000.0,
        now=renewed_at,
    )
    pool.release_hard_kv_lease(
        lease_a.lease_id,
        reason="interleaved_release_a",
        now=time.monotonic(),
    )
    pool.release_hard_kv_lease(
        lease_b.lease_id,
        reason="interleaved_release_b",
        now=time.monotonic(),
    )
    scheduler = _bare_scheduler(pool)

    batch = scheduler.take_continuum_hard_lease_event_batch()

    assert [(event.lease_id, event.event_type) for event in batch.events] == [
        (lease_a.lease_id, "acquired"),
        (lease_b.lease_id, "acquired"),
        (lease_a.lease_id, "renewed"),
        (lease_b.lease_id, "renewed"),
        (lease_a.lease_id, "terminal"),
        (lease_b.lease_id, "terminal"),
    ]
    assert {
        lease_id: tuple(event.event_type for event in events)
        for lease_id, events in batch.lease_groups
    } == {
        lease_a.lease_id: ("acquired", "renewed", "terminal"),
        lease_b.lease_id: ("acquired", "renewed", "terminal"),
    }


def _hold_one_cached_block(scheduler, source):
    pool = scheduler.kv_cache_manager.block_pool
    (block,) = pool.get_new_blocks(1)
    pool.cache_full_blocks(
        request=source,
        blocks=[block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=16,
        kv_cache_group_id=0,
    )
    acquired_at = time.monotonic()
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=10000.0,
        now=acquired_at,
    )
    pool.free_blocks([block])
    return block, lease, acquired_at


def _use_priority_queues(scheduler):
    from vllm.v1.core.sched.request_queue import (
        SchedulingPolicy,
        create_request_queue,
    )

    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.waiting = create_request_queue(scheduler.policy)
    scheduler.skipped_waiting = create_request_queue(scheduler.policy)
    scheduler.fork_fanout_admission_window = 0


def test_live_hard_admission_probe_matches_non_target_kv_block_and_release(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=5)
    pool = scheduler.kv_cache_manager.block_pool
    assert scheduler._continuum_hard_admission_observation_limit == 16384
    _use_priority_queues(scheduler)
    source, candidate = scheduler_utils.create_requests(
        2,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["live-nontarget-source", "live-nontarget-candidate"],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="live-nontarget-workflow",
        prompt_tokens=64,
    )
    _, lease, _ = _hold_one_cached_block(scheduler, source)

    try:
        scheduler.add_request(candidate)
        allocator_before = (
            tuple(
                block.block_id for block in pool.free_block_queue.get_all_free_blocks()
            ),
            pool.free_block_queue.num_free_blocks,
            tuple(block.ref_cnt for block in pool.blocks),
            pool.get_hard_kv_leases(),
        )

        output = scheduler.schedule()

        assert output.scheduled_new_reqs == []
        observations = scheduler.take_continuum_hard_admission_observations()
        assert len(observations) == 1
        observation = observations[0]
        result = observation.probe.counterfactual
        assert observation.actual_outcome == "kv_blocked"
        assert observation.prediction_consistent is True
        assert observation.probe.selection_scope == "all_active_hard_leases"
        assert observation.probe.lease_ids == (lease.lease_id,)
        assert result.marginal_reclaimable_blocks == 1
        assert result.candidate_overlap_blocks == 0
        assert result.effective_capacity_gain == 1
        assert result.kv_admission_flip is True
        assert (
            tuple(
                block.block_id for block in pool.free_block_queue.get_all_free_blocks()
            ),
            pool.free_block_queue.num_free_blocks,
            tuple(block.ref_cnt for block in pool.blocks),
            pool.get_hard_kv_leases(),
        ) == allocator_before

        pool.release_hard_kv_lease(
            lease.lease_id,
            reason="p0b2_live_differential",
            now=time.monotonic(),
        )
        released_output = scheduler.schedule()
        assert [request.req_id for request in released_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
    finally:
        scheduler.shutdown()


def test_live_hard_admission_probe_accepts_promoted_structured_output_head(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=5)
    _use_priority_queues(scheduler)
    source, candidate = scheduler_utils.create_requests(
        2,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["structured-source", "structured-candidate"],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="structured-workflow",
        prompt_tokens=64,
    )
    candidate.structured_output_request = SimpleNamespace(grammar=object())
    candidate.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    _, lease, _ = _hold_one_cached_block(scheduler, source)

    try:
        scheduler.add_request(candidate)
        assert not scheduler.waiting
        assert scheduler.skipped_waiting.peek_request() is candidate

        output = scheduler.schedule()

        assert output.scheduled_new_reqs == []
        assert candidate.status == RequestStatus.WAITING
        assert scheduler.skipped_waiting.peek_request() is candidate
        (observation,) = scheduler.take_continuum_hard_admission_observations()
        assert observation.probe.request_id == candidate.request_id
        assert observation.probe.lease_ids == (lease.lease_id,)
        assert observation.actual_outcome == "kv_blocked"
        assert observation.prediction_consistent is True
        assert scheduler.get_continuum_hard_scientific_status()["valid"] is True
    finally:
        scheduler.shutdown()


def test_live_hard_admission_probe_skips_preempted_resume(monkeypatch):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=8)
    _use_priority_queues(scheduler)
    source, candidate = scheduler_utils.create_requests(
        2,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["preempted-source", "preempted-candidate"],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="preempted-workflow",
        prompt_tokens=64,
    )
    _, lease, _ = _hold_one_cached_block(scheduler, source)

    try:
        scheduler.add_request(candidate)
        assert scheduler.waiting.peek_request() is candidate

        initial_output = scheduler.schedule()

        assert [request.req_id for request in initial_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        (initial_observation,) = scheduler.take_continuum_hard_admission_observations()
        assert initial_observation.actual_outcome == "admitted"
        assert initial_observation.probe.lease_ids == (lease.lease_id,)
        assert (
            scheduler._continuum_request_state[candidate.request_id][
                "first_admission_seen"
            ]
            is True
        )

        scheduler.running.remove(candidate)
        scheduler._preempt_request(candidate, time.monotonic())
        assert candidate.status == RequestStatus.PREEMPTED

        resumed_output = scheduler.schedule()

        assert resumed_output.scheduled_new_reqs == []
        assert candidate.status == RequestStatus.RUNNING
        assert candidate in scheduler.running
        assert not scheduler.waiting
        assert scheduler.take_continuum_hard_admission_observations() == ()
        assert scheduler.get_continuum_hard_scientific_status()["valid"] is True
    finally:
        scheduler.shutdown()


def test_live_hard_admission_revoke_all_flips_and_admits_in_same_schedule(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=5)
    _use_priority_queues(scheduler)
    source, candidate = scheduler_utils.create_requests(
        2,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["live-action-source", "live-action-candidate"],
    )
    candidate.kv_transfer_params = CurrentVLLMContinuumAdapter(
        block_size=16
    ).build_kv_params(
        program_id="live-action-workflow",
        program_order=0,
        turn_index=0,
        total_turns=2,
        tool_name="search",
        ttl_ms=0.0,
        mode="p4b_hard",
        prompt_tokens=64,
        trace_file="/tmp/live-action-workflow.jsonl",
        hard_admission_enabled=True,
        hard_admission_policy="revoke_all_on_flip_v1",
        run_id="p4b-test",
        phase="p4b",
    )
    pool = scheduler.kv_cache_manager.block_pool
    _, lease, _ = _hold_one_cached_block(scheduler, source)

    try:
        scheduler.add_request(candidate)

        output = scheduler.schedule()

        assert [request.req_id for request in output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        snapshot = scheduler.get_kv_cache_snapshot()
        (observation,) = snapshot["continuum_hard_admission_observations"]
        probe = observation["probe"]
        assert probe["counterfactual"]["kv_admission_flip"] is True
        assert probe["revocation_policy"] == "revoke_all_on_flip_v1"
        assert probe["revocation_applied"] is True
        assert probe["revoked_lease_ids"] == (lease.lease_id,)
        assert probe["revoked_marginal_reclaimable_blocks"] == 1
        assert observation["actual_outcome"] == "admitted"
        assert observation["prediction_consistent"] is True
        events = snapshot["continuum_hard_lease_events"]
        assert [event["event_type"] for event in events] == [
            "acquired",
            "terminal",
        ]
        assert all(
            isinstance(handle, str)
            for event in events
            for handle in event["content_handles"]
        )
        assert scheduler.take_continuum_hard_admission_observations() == ()
        assert scheduler.take_continuum_hard_lease_events() == ()
        assert pool.get_hard_kv_leases() == ()
        assert scheduler.continuum_stats["hard_admission_action_events"] == 1
        assert (
            scheduler.continuum_stats["hard_admission_flip_admitted_after_revocation"]
            == 1
        )
    finally:
        scheduler.shutdown()


def test_live_hard_admission_probe_target_overlap_has_no_release_gain(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=4)
    _use_priority_queues(scheduler)
    source, candidate = scheduler_utils.create_requests(
        2,
        num_tokens=64,
        max_tokens=1,
        same_prompt=True,
        block_size=16,
        req_ids=["live-target-source", "live-target-candidate"],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="live-target-workflow",
        prompt_tokens=64,
    )
    pool = scheduler.kv_cache_manager.block_pool
    _, lease, _ = _hold_one_cached_block(scheduler, source)

    try:
        scheduler.add_request(candidate)
        output = scheduler.schedule()

        assert output.scheduled_new_reqs == []
        (observation,) = scheduler.take_continuum_hard_admission_observations()
        result = observation.probe.counterfactual
        assert observation.actual_outcome == "kv_blocked"
        assert observation.prediction_consistent is True
        assert result.marginal_reclaimable_blocks == 1
        assert result.candidate_overlap_blocks == 1
        assert result.effective_capacity_gain == 0
        assert result.kv_admission_flip is False

        pool.release_hard_kv_lease(
            lease.lease_id,
            reason="p0b2_live_target_differential",
            now=time.monotonic(),
        )
        released_output = scheduler.schedule()
        assert released_output.scheduled_new_reqs == []
        assert scheduler.take_continuum_hard_admission_observations() == ()
    finally:
        scheduler.shutdown()


def test_live_hard_admission_probe_uses_truncated_plan_and_real_priority_head(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(
        monkeypatch,
        max_num_seqs=1,
        num_blocks=6,
        long_prefill_token_threshold=16,
    )
    _use_priority_queues(scheduler)
    source, candidate, queued_nonhead = scheduler_utils.create_requests(
        3,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["live-plan-source", "live-plan-head", "live-plan-nonhead"],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="live-plan-head-workflow",
        program_order=0,
        prompt_tokens=64,
    )
    queued_nonhead.kv_transfer_params = _hard_params(
        program_id="live-plan-nonhead-workflow",
        program_order=10,
        prompt_tokens=64,
    )
    _, lease, _ = _hold_one_cached_block(scheduler, source)

    try:
        scheduler.add_request(queued_nonhead)
        scheduler.add_request(candidate)
        assert scheduler.waiting.peek_request() is candidate

        output = scheduler.schedule()

        assert [request.req_id for request in output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        (observation,) = scheduler.take_continuum_hard_admission_observations()
        assert observation.probe.request_id == candidate.request_id
        assert observation.probe.lease_ids == (lease.lease_id,)
        assert observation.probe.num_new_local_computed_tokens == 0
        assert observation.probe.num_new_tokens == 16
        assert observation.probe.token_budget == 64
        assert observation.actual_outcome == "admitted"
        assert observation.prediction_consistent is True
        assert scheduler.get_continuum_hard_scientific_status()["valid"] is True
    finally:
        scheduler.shutdown()


def test_hard_arrival_event_uses_client_submit_against_logical_deadline():
    pool = BlockPool(num_gpu_blocks=2, enable_caching=True, hash_block_size=16)
    scheduler = _bare_scheduler(pool)
    source_params = _hard_params(
        ttl_ms=250.0,
        logical_ttl_ms=20.0,
        event_time_enabled=True,
    )
    source = _request("event-time-source", source_params, num_blocks=1)
    (block,) = _cache_request_blocks(pool, source, 1)
    acquired_at = time.monotonic()
    lease = pool.acquire_hard_kv_lease(
        source.request_id,
        [block],
        max_hold_ms=250.0,
        now=acquired_at,
    )
    record = scheduler._hard_retention_record(
        source,
        params=source_params,
        lease=lease,
    )
    child_params = _hard_params(
        turn_index=1,
        ttl_ms=250.0,
        logical_ttl_ms=20.0,
        event_time_enabled=True,
    )

    child_params["continuum_client_submit_mono"] = acquired_at + 0.005
    on_time = scheduler._hard_arrival_event_status(
        record,
        child_params,
        scheduler_arrival_mono=acquired_at + 0.100,
    )
    child_params["continuum_client_submit_mono"] = acquired_at + 0.025
    late = scheduler._hard_arrival_event_status(
        record,
        child_params,
        scheduler_arrival_mono=acquired_at + 0.100,
    )
    child_params["continuum_client_submit_mono"] = acquired_at + 0.020
    at_deadline = scheduler._hard_arrival_event_status(
        record,
        child_params,
        scheduler_arrival_mono=acquired_at + 0.100,
    )

    assert on_time["mode"] == "client_submit_event_time"
    assert on_time["eligible"] is True
    assert on_time["logical_lateness_ms"] == pytest.approx(-15.0)
    assert late["eligible"] is False
    assert late["logical_lateness_ms"] == pytest.approx(5.0)
    assert at_deadline["eligible"] is False
    assert at_deadline["logical_lateness_ms"] == pytest.approx(0.0)
    pool.release_hard_kv_lease(
        lease.lease_id,
        reason="test_teardown",
        now=time.monotonic(),
    )


def test_selective_episode_releases_joint_shared_generation_on_second_probe(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=5)
    _use_priority_queues(scheduler)
    source, candidate = scheduler_utils.create_requests(
        2,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=["selective-shared-source", "selective-shared-candidate"],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="selective-shared-workflow",
        prompt_tokens=64,
        admission_policy="selective_episode_v1",
        episode_min_attempts=2,
    )
    pool = scheduler.kv_cache_manager.block_pool
    block, lease_a, _ = _hold_one_cached_block(scheduler, source)
    pool.touch([block])
    lease_b = pool.acquire_hard_kv_lease(
        "selective-shared-owner-b",
        [block],
        max_hold_ms=10000.0,
        now=time.monotonic(),
    )
    pool.free_blocks([block])

    try:
        scheduler.add_request(candidate)
        first_output = scheduler.schedule()
        (first_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert first_output.scheduled_new_reqs == []
        assert first_observation.actual_outcome == "kv_blocked"
        assert first_observation.probe.episode_attempt_index == 1
        assert first_observation.probe.probe_duration_ns > 0
        assert first_observation.probe.subset_enumeration_complete is True
        assert len(first_observation.probe.subset_counterfactuals) == 3
        assert first_observation.probe.selected_subset_lease_ids == (
            lease_a.lease_id,
            lease_b.lease_id,
        )
        assert first_observation.probe.revocation_applied is False

        second_output = scheduler.schedule()
        (second_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert [request.req_id for request in second_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        assert second_observation.actual_outcome == "admitted"
        assert second_observation.probe.episode_id == (
            first_observation.probe.episode_id
        )
        assert second_observation.probe.episode_attempt_index == 2
        assert second_observation.probe.revocation_applied is True
        assert second_observation.probe.revoked_lease_ids == (
            lease_a.lease_id,
            lease_b.lease_id,
        )
        assert second_observation.prediction_consistent is True
        assert pool.get_hard_kv_leases() == ()
        assert scheduler.continuum_stats["hard_admission_subset_counterfactuals"] == 6
    finally:
        scheduler.shutdown()


def test_selective_episode_preserves_arrived_lease_when_other_release_flips(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=6)
    _use_priority_queues(scheduler)
    source_a, source_b, candidate = scheduler_utils.create_requests(
        3,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=[
            "selective-arrived-source",
            "selective-unarrived-source",
            "selective-critical-candidate",
        ],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="selective-critical-workflow",
        prompt_tokens=64,
        admission_policy="selective_episode_v1",
        episode_min_attempts=2,
    )
    _, arrived_lease, _ = _hold_one_cached_block(scheduler, source_a)
    _, unarrived_lease, _ = _hold_one_cached_block(scheduler, source_b)
    scheduler._continuum_request_state["already-arrived-child"] = {
        "hard_prior_lease_id": arrived_lease.lease_id,
        "hard_prior_released": False,
        "prior_retention": {"retained_tokens": 16},
    }

    try:
        scheduler.add_request(candidate)
        first_output = scheduler.schedule()
        (first_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert first_output.scheduled_new_reqs == []
        assert first_observation.probe.selected_subset_lease_ids == (
            unarrived_lease.lease_id,
        )

        second_output = scheduler.schedule()
        (second_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert [request.req_id for request in second_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        assert second_observation.probe.revoked_lease_ids == (unarrived_lease.lease_id,)
        assert [
            lease.lease_id
            for lease in scheduler.kv_cache_manager.block_pool.get_hard_kv_leases()
        ] == [arrived_lease.lease_id]
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "admission_policy",
    [
        "selective_episode_v2",
        "selective_episode_v3",
        "selective_episode_v4",
        "selective_episode_v5",
    ],
)
def test_value_tiebreak_changes_only_equal_cost_subset(
    monkeypatch,
    admission_policy,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=6)
    _use_priority_queues(scheduler)
    source_high, source_low, candidate = scheduler_utils.create_requests(
        3,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=[
            "value-high-source",
            "value-low-source",
            "value-critical-candidate",
        ],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="value-critical-workflow",
        prompt_tokens=64,
        admission_policy=admission_policy,
        episode_min_attempts=2,
        subset_limit=4,
    )
    _, high_lease, _ = _hold_one_cached_block(scheduler, source_high)
    _, low_lease, _ = _hold_one_cached_block(scheduler, source_low)
    high_params = _hard_params(
        program_id="value-high-workflow",
        logical_ttl_ms=40.0,
    )
    low_params = _hard_params(
        program_id="value-low-workflow",
        logical_ttl_ms=10.0,
    )
    _hard_retention(scheduler, source_high, high_params, high_lease)
    _hard_retention(scheduler, source_low, low_params, low_lease)

    try:
        scheduler.add_request(candidate)
        first_output = scheduler.schedule()
        (first_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert first_output.scheduled_new_reqs == []
        probe = first_observation.probe
        assert probe.legacy_selected_subset_lease_ids == (high_lease.lease_id,)
        assert probe.ttl_value_selected_subset_lease_ids == (low_lease.lease_id,)
        expected_selection = (
            (low_lease.lease_id,)
            if admission_policy
            in (
                "selective_episode_v3",
                "selective_episode_v4",
                "selective_episode_v5",
            )
            else (high_lease.lease_id,)
        )
        assert probe.selected_subset_lease_ids == expected_selection
        singleton_values = {
            subset.lease_ids: subset.logical_ttl_token_ms
            for subset in probe.subset_counterfactuals
            if len(subset.lease_ids) == 1
        }
        assert singleton_values[(high_lease.lease_id,)] == pytest.approx(640.0)
        assert singleton_values[(low_lease.lease_id,)] == pytest.approx(160.0)

        second_output = scheduler.schedule()
        (second_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert [request.req_id for request in second_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        assert second_observation.probe.revoked_lease_ids == expected_selection
        assert second_observation.prediction_consistent is True
    finally:
        scheduler.shutdown()


def test_adaptive_headroom_releases_v5_base_plus_one_bounded_lease(monkeypatch):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=6)
    _use_priority_queues(scheduler)
    source_high, source_low, candidate = scheduler_utils.create_requests(
        3,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=[
            "headroom-high-source",
            "headroom-low-source",
            "headroom-candidate",
        ],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="headroom-target-workflow",
        prompt_tokens=64,
        admission_policy="selective_episode_v5_adaptive_headroom",
        episode_min_attempts=2,
        subset_limit=4,
        adaptive_headroom_max_extra_leases=1,
        adaptive_headroom_max_extra_blocks=128,
    )
    _, high_lease, _ = _hold_one_cached_block(scheduler, source_high)
    _, low_lease, _ = _hold_one_cached_block(scheduler, source_low)
    _hard_retention(
        scheduler,
        source_high,
        _hard_params(program_id="headroom-high-workflow", logical_ttl_ms=40.0),
        high_lease,
    )
    _hard_retention(
        scheduler,
        source_low,
        _hard_params(program_id="headroom-low-workflow", logical_ttl_ms=10.0),
        low_lease,
    )

    try:
        scheduler.add_request(candidate)
        first_output = scheduler.schedule()
        (first_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert first_output.scheduled_new_reqs == []
        first_probe = first_observation.probe
        assert first_probe.expected_loss_selected_subset_lease_ids == (
            low_lease.lease_id,
        )
        assert set(first_probe.adaptive_headroom_selected_subset_lease_ids) == {
            high_lease.lease_id,
            low_lease.lease_id,
        }
        assert first_probe.adaptive_headroom_extra_lease_ids == (high_lease.lease_id,)

        second_output = scheduler.schedule()
        (second_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert [request.req_id for request in second_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        assert set(second_observation.probe.revoked_lease_ids) == {
            high_lease.lease_id,
            low_lease.lease_id,
        }
        assert scheduler.continuum_stats["hard_admission_adaptive_headroom_events"] == 1
        assert (
            scheduler.continuum_stats["hard_admission_adaptive_headroom_extra_leases"]
            == 1
        )
        assert (
            scheduler.continuum_stats["hard_admission_adaptive_headroom_extra_blocks"]
            == 1
        )
        assert scheduler.continuum_stats["schedule_steps"] == 2
        assert scheduler.continuum_stats["schedule_active_sequences_max"] >= 1
        assert scheduler.continuum_stats["schedule_batch_tokens_max"] >= 1
    finally:
        scheduler.shutdown()


def test_criticality_blind_policy_matches_budget_and_changes_victims(monkeypatch):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=7)
    _use_priority_queues(scheduler)
    source_a, source_b, source_critical, candidate = scheduler_utils.create_requests(
        4,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=[
            "blind-cheap-source",
            "blind-expensive-source",
            "blind-critical-source",
            "blind-candidate",
        ],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="blind-target-workflow",
        prompt_tokens=64,
        admission_policy=CRITICALITY_BLIND_BUDGET_MATCHED_POLICY,
        episode_min_attempts=2,
        subset_limit=4,
        adaptive_headroom_max_extra_leases=1,
        adaptive_headroom_max_extra_blocks=128,
    )
    _, lease_a, _ = _hold_one_cached_block(scheduler, source_a)
    _, lease_b, _ = _hold_one_cached_block(scheduler, source_b)
    _, critical_lease, _ = _hold_one_cached_block(scheduler, source_critical)
    _hard_retention(
        scheduler,
        source_a,
        _hard_params(program_id="blind-cheap-workflow", logical_ttl_ms=4000.0),
        lease_a,
    )
    _hard_retention(
        scheduler,
        source_b,
        _hard_params(
            program_id="blind-expensive-workflow",
            logical_ttl_ms=8000.0,
        ),
        lease_b,
    )
    _, critical_record = _hard_retention(
        scheduler,
        source_critical,
        _hard_params(
            program_id="blind-critical-workflow",
            logical_ttl_ms=2000.0,
            initial_continuation_state="critical_pending",
            critical_path_weight=100.0,
        ),
        critical_lease,
    )
    critical_record["continuation_state"] = "confirmed_pending"

    try:
        scheduler.add_request(candidate)
        first_output = scheduler.schedule()
        (first_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert first_output.scheduled_new_reqs == []
        first_probe = first_observation.probe
        assert set(first_probe.criticality_aware_shadow_subset_lease_ids) == {
            lease_a.lease_id,
            lease_b.lease_id,
        }
        assert set(first_probe.criticality_blind_budget_matched_subset_lease_ids) == {
            lease_a.lease_id,
            critical_lease.lease_id,
        }
        assert first_probe.criticality_aware_shadow_reclaimable_blocks == 2
        assert first_probe.criticality_blind_budget_matched_reclaimable_blocks == 2
        assert first_probe.criticality_blind_budget_matched_candidate_count == 3
        assert first_probe.criticality_blind_budget_match is True
        assert first_probe.criticality_blind_victim_contrast is True
        assert first_probe.revocation_applied is False

        second_output = scheduler.schedule()
        (second_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert [request.req_id for request in second_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        assert set(second_observation.probe.revoked_lease_ids) == {
            lease_a.lease_id,
            critical_lease.lease_id,
        }
        assert second_observation.prediction_consistent is True
        remaining_lease_ids = {
            lease.lease_id
            for lease in scheduler.kv_cache_manager.block_pool.get_hard_kv_leases()
        }
        assert lease_b.lease_id in remaining_lease_ids
        snapshot = scheduler._hard_admission_snapshot()
        assert snapshot["counters"]["hard_admission_criticality_blind_actions"] == 1
        assert (
            snapshot["counters"]["hard_admission_criticality_blind_victim_contrasts"]
            == 1
        )
        assert (
            snapshot["counters"]["hard_admission_criticality_blind_no_contrasts"] == 0
        )
        assert (
            snapshot["counters"]["hard_admission_criticality_blind_matched_candidates"]
            == 3
        )
        assert snapshot["last_flip"]["criticality_blind_budget_match"] is True
        assert snapshot["last_flip"]["criticality_blind_victim_contrast"] is True
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "admission_policy",
    [
        "selective_episode_v2",
        "selective_episode_v3",
        "selective_episode_v4",
        "selective_episode_v5",
    ],
)
def test_selective_episode_full_release_fallback_restores_progress(
    monkeypatch,
    admission_policy,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=7)
    _use_priority_queues(scheduler)
    *sources, candidate = scheduler_utils.create_requests(
        5,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=[
            "selective-overflow-source-a",
            "selective-overflow-source-b",
            "selective-overflow-source-c",
            "selective-overflow-source-d",
            "selective-overflow-candidate",
        ],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="selective-overflow-workflow",
        prompt_tokens=64,
        admission_policy=admission_policy,
        episode_min_attempts=2,
        subset_limit=3,
    )
    pool = scheduler.kv_cache_manager.block_pool
    leases = tuple(_hold_one_cached_block(scheduler, source)[1] for source in sources)

    try:
        scheduler.add_request(candidate)
        first_output = scheduler.schedule()
        (first_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert first_output.scheduled_new_reqs == []
        assert first_observation.actual_outcome == "kv_blocked"
        assert first_observation.probe.episode_attempt_index == 1
        assert first_observation.probe.subset_enumeration_complete is False
        assert first_observation.probe.subset_counterfactuals == ()
        assert first_observation.probe.selected_subset_lease_ids == ()
        assert first_observation.probe.revocation_applied is False
        assert first_observation.probe.progress_fallback_applied is False

        second_output = scheduler.schedule()
        (second_observation,) = scheduler.take_continuum_hard_admission_observations()

        assert [request.req_id for request in second_output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        assert second_observation.actual_outcome == "admitted"
        assert second_observation.prediction_consistent is True
        assert second_observation.probe.episode_attempt_index == 2
        assert second_observation.probe.revocation_applied is True
        assert second_observation.probe.progress_fallback_applied is True
        assert second_observation.probe.revoked_lease_ids == tuple(
            lease.lease_id for lease in leases
        )
        assert pool.get_hard_kv_leases() == ()
        assert scheduler.continuum_stats["hard_admission_progress_fallback_events"] == 1
        terminal_reasons = {
            event.reason
            for event in scheduler.take_continuum_hard_lease_event_batch().events
            if event.event_type == "terminal"
        }
        assert terminal_reasons == {"admission_episode_progress_fallback"}
    finally:
        scheduler.shutdown()


def test_v5_ranked_overlimit_fallback_releases_bounded_low_loss_prefix(
    monkeypatch,
):
    from tests.v1.core import utils as scheduler_utils

    scheduler = _real_scheduler(monkeypatch, max_num_seqs=2, num_blocks=8)
    _use_priority_queues(scheduler)
    *sources, candidate = scheduler_utils.create_requests(
        5,
        num_tokens=64,
        max_tokens=1,
        same_prompt=False,
        block_size=16,
        req_ids=[
            "ranked-low-a",
            "ranked-low-b",
            "ranked-low-c",
            "ranked-critical",
            "ranked-candidate",
        ],
    )
    candidate.kv_transfer_params = _hard_params(
        program_id="ranked-target-workflow",
        prompt_tokens=64,
        admission_policy="selective_episode_v5_adaptive_headroom",
        episode_min_attempts=1,
        subset_limit=3,
        overlimit_policy=HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX,
        adaptive_headroom_max_extra_leases=1,
        adaptive_headroom_max_extra_blocks=128,
    )
    leases = []
    for source, logical_ttl_ms, critical_weight in zip(
        sources,
        (10.0, 20.0, 30.0, 40.0),
        (0.0, 0.0, 0.0, 100.0),
        strict=True,
    ):
        _, lease, _ = _hold_one_cached_block(scheduler, source)
        _hard_retention(
            scheduler,
            source,
            _hard_params(
                program_id=f"{source.request_id}-workflow",
                logical_ttl_ms=logical_ttl_ms,
                critical_path_weight=critical_weight,
            ),
            lease,
        )
        leases.append(lease)

    try:
        scheduler.add_request(candidate)
        output = scheduler.schedule()
        (observation,) = scheduler.take_continuum_hard_admission_observations()

        assert [request.req_id for request in output.scheduled_new_reqs] == [
            candidate.request_id
        ]
        probe = observation.probe
        assert observation.actual_outcome == "admitted"
        assert observation.prediction_consistent is True
        assert probe.overlimit_policy == HARD_ADMISSION_OVERLIMIT_V5_RANKED_PREFIX
        assert probe.subset_enumeration_complete is False
        assert probe.progress_fallback_applied is False
        assert probe.ranked_fallback_applied is True
        assert probe.ranked_fallback_order == tuple(
            lease.lease_id for lease in leases
        )
        assert probe.expected_loss_selected_subset_lease_ids == (
            leases[0].lease_id,
        )
        assert probe.adaptive_headroom_selected_subset_lease_ids == (
            leases[0].lease_id,
            leases[1].lease_id,
        )
        assert probe.revoked_lease_ids == (
            leases[0].lease_id,
            leases[1].lease_id,
        )
        assert probe.release_overshoot_blocks == 1
        assert probe.ranked_fallback_evaluations > 0
        assert [
            lease.lease_id
            for lease in scheduler.kv_cache_manager.block_pool.get_hard_kv_leases()
        ] == [leases[2].lease_id, leases[3].lease_id]
        counters = scheduler._hard_admission_snapshot()["counters"]
        assert counters["hard_admission_ranked_fallback_events"] == 1
        assert counters["hard_admission_ranked_fallback_leases"] == 2
        assert counters["hard_admission_ranked_fallback_reclaimed_blocks"] == 2
        assert counters["hard_admission_ranked_fallback_evaluations"] > 0
        assert counters["hard_admission_ranked_fallback_overshoot_blocks"] == 1
    finally:
        scheduler.shutdown()
