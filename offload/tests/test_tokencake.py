import json
from pathlib import Path
from types import SimpleNamespace

from offload.benchmarks.dag_policy.models import DAGNode, WorkflowSpec
from offload.benchmarks.tokencake.aggregate import aggregate_results
from offload.benchmarks.tokencake.runner import (
    _build_margin_output_audit,
    _build_tokencake_comparisons,
    _effective_space_reservation,
    _prefix_friendly_priority_order,
    _run_phase,
    _run_tool,
    _should_defer_for_space,
    _token_logprob_audit,
)
from offload.core.tokencake import (
    AgentSnapshot,
    FunctionDurationPredictor,
    SpaceReservationPlan,
    SpaceSchedulerPolicy,
    TimeSchedulerPolicy,
    TokencakeConfig,
    WaitingRequest,
    gradual_reservation_targets,
)
from offload.runtime.tokencake import (
    CPUBlockBuffer,
    FunctionCallState,
    TokencakeActionKind,
    TokencakeTimeScheduler,
)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return text.split()

    def decode(self, token_ids):
        return " ".join(str(token) for token in token_ids)


class FakeLLM:
    def __init__(self):
        self.prefetch_calls = []
        self.generate_calls = 0

    def reset_prefix_cache(self, reset_connector=False):
        del reset_connector
        return True

    def generate(self, prompts, samplings, use_tqdm=False):
        del use_tqdm
        self.generate_calls += 1
        outputs = []
        for prompt, sampling in zip(prompts, samplings):
            token_ids = prompt.split()
            params = (getattr(sampling, "extra_args", None) or {}).get(
                "kv_transfer_params"
            )
            cached = len(token_ids) // 2 if params else 0
            outputs.append(
                SimpleNamespace(
                    prompt_token_ids=token_ids,
                    num_cached_tokens=cached,
                    metrics=SimpleNamespace(first_token_latency=0.001),
                    outputs=[SimpleNamespace(token_ids=[1], text=" action")],
                )
            )
        return outputs

    def get_kv_cache_snapshot(self):
        total_blocks = 63
        used_blocks = min(total_blocks, self.generate_calls * 8)
        return {
            "total_blocks": total_blocks,
            "used_blocks": used_blocks,
            "free_blocks": total_blocks - used_blocks,
            "usage_ratio": used_blocks / total_blocks,
            "interval_peak_used_blocks": used_blocks,
            "interval_peak_usage_ratio": used_blocks / total_blocks,
            "prefix_cache_evicted_blocks": self.generate_calls,
            "engine_core_module_file": "/fake/vllm/v1/engine/core.py",
        }

    def prefetch_kv_cache(
        self,
        *,
        prompt_token_ids,
        kv_transfer_params,
        request_id,
        timeout_s,
    ):
        del kv_transfer_params, timeout_s
        self.prefetch_calls.append((request_id, len(prompt_token_ids)))
        return {
            "started": True,
            "completed": True,
            "loaded_tokens": len(prompt_token_ids),
            "local_gpu_hit_tokens": 0,
            "external_hit_tokens": len(prompt_token_ids),
            "wall_ms": 0.1,
            "reason": "completed",
        }


def test_duration_predictor_combines_hint_and_ewma():
    predictor = FunctionDurationPredictor(
        TokencakeConfig(prediction_hint_weight=0.25, history_ewma_weight=0.5)
    )
    assert predictor.predict("search", 400.0) == 400.0
    predictor.observe("search", 200.0)
    predictor.observe("search", 300.0)
    assert predictor.predict("search", 400.0) == 287.5


def test_time_scheduler_requires_useful_waiting_request():
    policy = TimeSchedulerPolicy(
        TokencakeConfig(d2h_ms_per_block=1.0, h2d_ms_per_block=1.0)
    )
    rejected = policy.decide(
        predicted_function_ms=100.0,
        num_blocks=10,
        throughput_tokens_per_ms=2.0,
        waiting_requests=(WaitingRequest("large", 200, 5),),
    )
    assert not rejected.should_offload
    assert rejected.computable_tokens == 160

    admitted = policy.decide(
        predicted_function_ms=100.0,
        num_blocks=10,
        throughput_tokens_per_ms=2.0,
        waiting_requests=(
            WaitingRequest("small", 80, 4),
            WaitingRequest("best-fit", 150, 8),
        ),
    )
    assert admitted.should_offload
    assert admitted.selected_request_id == "best-fit"


def test_space_scheduler_adjusts_pool_and_partitions_critical_agents():
    scheduler = SpaceSchedulerPolicy(
        TokencakeConfig(
            critical_ratio=0.5,
            initial_reserve_ratio=0.1,
            reserve_adjustment_step=0.1,
            gpu_usage_high=0.8,
        )
    )
    agents = (
        AgentSnapshot("planner", 3, 4, 100.0, 800, 20),
        AgentSnapshot("reviewer", 4, 1, 400.0, 400, 30),
        AgentSnapshot("worker", 1, 1, 10.0, 1600, 50),
        AgentSnapshot("tester", 2, 1, 20.0, 600, 10),
    )
    plan = scheduler.update(
        used_gpu_blocks=90,
        total_gpu_blocks=100,
        agents=agents,
    )
    assert plan.total_reserve_ratio == 0.2
    assert plan.total_reserved_blocks == 20
    assert len(plan.critical_agents) == 2
    assert sum(plan.reserved_blocks_by_agent.values()) == 20


def test_space_admission_uses_active_critical_agent_reservations():
    plan = SpaceReservationPlan(
        gpu_usage_ratio=0.75,
        total_reserve_ratio=0.5,
        total_reserved_blocks=32,
        critical_agents=("planner",),
        reserved_blocks_by_agent={"planner": 32},
        priorities={},
    )
    active_node = SimpleNamespace(node=SimpleNamespace(agent_id="planner"))
    context = SimpleNamespace(
        phase="tokencake_reservation_only",
        args=SimpleNamespace(
            block_size=4,
            output_tokens=4,
            num_gpu_blocks_override=64,
        ),
        active_calls={"call": (None, active_node)},
        latest_kv_snapshot=None,
    )
    selected = [
        SimpleNamespace(
            prompt_tokens=40,
            node_state=SimpleNamespace(node=SimpleNamespace(agent_id="worker")),
        )
    ]

    assert _effective_space_reservation(context, "worker", plan) == (32, 0)
    assert _should_defer_for_space(context, selected, plan)

    context.active_calls.clear()
    assert _effective_space_reservation(context, "worker", plan) == (0, 0)
    assert not _should_defer_for_space(context, selected, plan)


def test_gradual_reservation_targets_are_monotonic_and_complete():
    assert gradual_reservation_targets(10, 4) == (3, 5, 8, 10)
    assert gradual_reservation_targets(0, 4) == ()


def test_priority_order_keeps_fcfs_anchor_and_fills_by_prefix_affinity():
    def job(index, ready_ms, tokens, agent="worker", turn="pre"):
        node = SimpleNamespace(agent_id=agent, node_id=f"node-{index}")
        return SimpleNamespace(
            slot=SimpleNamespace(workflow_index=index),
            node_state=SimpleNamespace(
                node=node,
                ready_since_ms=ready_ms,
                pre_token_ids=tokens,
            ),
            turn=turn,
            prompt_token_ids=tokens,
        )

    anchor = job(0, 0.0, [1, 2, 3, 4])
    unrelated = job(1, 1.0, [9, 9, 9, 9])
    affinity = job(2, 2.0, [1, 2, 3, 8])
    plan = SpaceReservationPlan(
        gpu_usage_ratio=0.5,
        total_reserve_ratio=0.1,
        total_reserved_blocks=6,
        critical_agents=("worker",),
        reserved_blocks_by_agent={"worker": 6},
        priorities={},
    )

    ordered = _prefix_friendly_priority_order(
        [unrelated, affinity, anchor],
        plan,
        block_size=2,
        batch_size=2,
    )

    assert ordered[:2] == [anchor, affinity]


def test_event_runtime_handles_predictive_and_fallback_prefetch():
    scheduler = TokencakeTimeScheduler(
        TokencakeConfig(
            d2h_ms_per_block=1.0,
            h2d_ms_per_block=1.0,
            gradual_reservation_cycles=2,
        )
    )
    record, actions = scheduler.call_start(
        call_id="call-1",
        function_type="search",
        agent_id="planner",
        num_blocks=10,
        now_ms=0.0,
        throughput_tokens_per_ms=2.0,
        waiting_requests=(WaitingRequest("queued", 100, 8),),
        developer_hint_ms=100.0,
    )
    assert record.state == FunctionCallState.OFFLOADING
    assert actions[0].kind == TokencakeActionKind.OFFLOAD_D2H
    scheduler.complete_action(actions[0])
    reservation = scheduler.poll(50.0)
    assert reservation
    assert all(action.kind == TokencakeActionKind.RESERVE_GPU for action in reservation)
    fallback = scheduler.call_finish("call-1", now_ms=60.0)
    assert fallback[0].fallback
    assert scheduler.complete_action(fallback[0]) == FunctionCallState.FINISHED
    assert scheduler.summary()["fallback_prefetches"] == 1


def test_event_runtime_accepts_oracle_duration_override():
    scheduler = TokencakeTimeScheduler(
        TokencakeConfig(
            d2h_ms_per_block=1.0,
            h2d_ms_per_block=1.0,
        )
    )

    record, _actions = scheduler.call_start(
        call_id="oracle-call",
        function_type="search",
        agent_id="planner",
        num_blocks=10,
        now_ms=0.0,
        throughput_tokens_per_ms=2.0,
        waiting_requests=(WaitingRequest("queued", 100, 8),),
        developer_hint_ms=10.0,
        predicted_duration_override_ms=250.0,
    )

    assert record.decision.predicted_function_ms == 250.0
    assert record.prefetch_due_ms == 240.0


def test_cpu_block_buffer_reuses_released_slots():
    buffer = CPUBlockBuffer(4)
    first = buffer.allocate(3)
    assert first == (0, 1, 2)
    assert buffer.allocate(2) is None
    buffer.release((1, 2))
    second = buffer.allocate(2)
    assert set(second or ()) == {1, 2}
    assert buffer.stats()["allocated_blocks"] == 3


def test_token_logprob_audit_records_chosen_margin():
    output = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                token_ids=[7],
                logprobs=[
                    {
                        7: SimpleNamespace(logprob=-0.1, rank=1),
                        9: SimpleNamespace(logprob=-0.3, rank=2),
                    }
                ],
            )
        ]
    )

    assert _token_logprob_audit(output) == [
        {
            "position": 0,
            "chosen_token_id": 7,
            "chosen_logprob": -0.1,
            "chosen_rank": 1,
            "runner_up_token_id": 9,
            "runner_up_logprob": -0.3,
            "margin": 0.19999999999999998,
        }
    ]


def test_margin_output_audit_accepts_near_tie_and_causal_post_turn():
    def workflow(pre_tokens, post_tokens, pre_margin):
        return {
            "workflow_index": 0,
            "generated_token_ids_by_turn": {
                "worker:pre": pre_tokens,
                "worker:post": post_tokens,
            },
            "generated_token_logprobs_by_turn": {
                "worker:pre": [{"margin": pre_margin}],
                "worker:post": [{"margin": 4.0}],
            },
        }

    audit = _build_margin_output_audit(
        [workflow([1], [3], 0.125)],
        [workflow([2], [4], 1.0)],
        tolerance=0.125,
    )

    assert audit["valid"]
    assert [row["reason"] for row in audit["mismatches"]] == [
        "top2_margin_within_tolerance",
        "caused_by_tolerated_pre_turn",
    ]


def test_tool_result_uses_deterministic_target_duration():
    result = _run_tool("call", "search", 0.0)

    assert result["result"] == "search completed in 0.0 ms"
    assert result["target_ms"] == 0.0


def test_full_phase_executes_two_turn_dag_and_real_prefetch_contract(tmp_path: Path):
    workflow = WorkflowSpec(
        record={"scenario": "test"},
        shared_text="shared prompt",
        shared_token_count=2,
        l0_token_count=1,
        nodes=[
            DAGNode("planner", "planner", "planner", ()),
            DAGNode("worker", "worker", "branch", ("planner",)),
            DAGNode("reviewer", "reviewer", "reviewer", ("worker",)),
        ],
    )
    args = SimpleNamespace(
        output=str(tmp_path / "result.json"),
        sample_index=0,
        block_size=4,
        output_tokens=1,
        max_model_len=128,
        num_gpu_blocks_override=64,
        batch_size=1,
        langgraph_max_num_seqs=2,
        throughput_tokens_per_ms=100.0,
        tool_mean_ms=5.0,
        poll_interval_ms=1.0,
        cpu_buffer_blocks=128,
        prefetch_timeout_s=1.0,
        prediction_hint_weight=0.5,
        history_ewma_weight=0.5,
        transfer_fixed_ms=0.0,
        d2h_ms_per_block=0.01,
        h2d_ms_per_block=0.01,
        critical_ratio=0.5,
        static_priority_weight=1.0,
        gpu_usage_high=0.85,
        gpu_usage_low=0.60,
        reserve_adjustment_step=0.05,
        initial_reserve_ratio=0.10,
        min_reserve_ratio=0.0,
        max_reserve_ratio=0.50,
        gradual_reservation_cycles=2,
    )
    llm = FakeLLM()
    sampling = SimpleNamespace(extra_args=None)

    phase = _run_phase(
        phase="tokencake_full",
        args=args,
        llm=llm,
        sampling=sampling,
        tokenizer=FakeTokenizer(),
        workflow_specs=[workflow, workflow],
        tool_durations_ms={
            (0, "planner"): 5.0,
            (0, "worker"): 5.0,
            (1, "planner"): 5.0,
            (1, "worker"): 5.0,
        },
    )

    assert phase["summary"]["workflows"] == 2
    assert phase["summary"]["tokencake_time"]["offloaded_calls"] > 0
    assert phase["summary"]["tokencake_space_updates"] > 0
    assert all(
        row["output_node_ids"] == ["planner", "reviewer", "worker"]
        for row in phase["workflow_results"]
    )
    assert llm.prefetch_calls

    space_phase = _run_phase(
        phase="tokencake_space",
        args=args,
        llm=FakeLLM(),
        sampling=SimpleNamespace(extra_args=None),
        tokenizer=FakeTokenizer(),
        workflow_specs=[workflow, workflow],
        tool_durations_ms={
            (0, "planner"): 5.0,
            (0, "worker"): 5.0,
            (1, "planner"): 5.0,
            (1, "worker"): 5.0,
        },
    )
    assert space_phase["space_plans"][0]["gpu_usage_ratio"] == 0
    assert any(plan["gpu_usage_ratio"] > 0 for plan in space_phase["space_plans"])

    baseline = {**space_phase, "name": "baseline_vllm"}
    comparisons = _build_tokencake_comparisons([baseline, phase])
    assert "tokencake_full_vs_baseline" in comparisons

    result_paths = []
    for seed in (0, 1):
        result_path = tmp_path / f"seed{seed}.json"
        phases = [
            {**baseline, "name": "baseline_vllm"},
            {**phase, "name": "tokencake_time"},
            {**space_phase, "name": "tokencake_reservation_only"},
            {**space_phase, "name": "tokencake_priority_only"},
            {**space_phase, "name": "tokencake_space"},
            {**phase, "name": "tokencake_full"},
        ]
        result_path.write_text(
            json.dumps(
                {
                    "schema_version": "tokencake_reproduction_v1",
                    "paper": "Tokencake",
                    "model": "fake",
                    "dataset": "fake",
                    "config": {"seed": seed},
                    "guardrail": {"valid": True},
                    "phases": phases,
                }
            ),
            encoding="utf-8",
        )
        result_paths.append(result_path)
    aggregate = aggregate_results(result_paths)
    assert aggregate["runs"] == 2
    assert (
        aggregate["paired_workflow_wall_speedup_vs_baseline"]["tokencake_full"]["count"]
        == 2
    )
