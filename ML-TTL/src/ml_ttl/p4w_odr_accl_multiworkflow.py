"""Qualify ACCL pressure with two concurrent Open Deep Research workflows."""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import shlex
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_ttl import p4v_odr_accl_canary as p4v

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "p4w_20260803_qwen3_8b_single_4090_odr_dual_observe_v1"
PHASE = "p4w-odr-dual-observe"
STAGGER_MS = 2_000.0
TASKS = (
    (
        "Compare lithium-ion, sodium-ion, and flow batteries for grid storage. "
        "Use separate research branches for each technology and compare "
        "technical fit, cost drivers, safety, maturity, and duration."
    ),
    (
        "Compare United States, European Union, and China semiconductor "
        "industrial policy. Use separate research branches for each region "
        "and compare incentives, supply-chain strategy, implementation risk, "
        "and industrial strengths."
    ),
)

_ACTIVE_TRACKER: contextvars.ContextVar[p4v.LeaseTracker | None] = (
    contextvars.ContextVar("p4w_active_tracker", default=None)
)


def _request_kwargs_with_node_override(
    model: Any,
    kwargs: dict[str, Any],
    override: dict[str, Any] | None,
) -> dict[str, Any]:
    request_kwargs = dict(kwargs)
    extra_body = dict(getattr(model, "extra_body", None) or {})
    extra_body.update(dict(request_kwargs.get("extra_body") or {}))
    if override:
        unknown = set(override) - {"max_tokens", "chat_template_kwargs"}
        if unknown:
            raise ValueError(f"unsupported node request override: {sorted(unknown)}")
        if "max_tokens" in override:
            request_kwargs["max_tokens"] = int(override["max_tokens"])
        if override.get("chat_template_kwargs") is not None:
            chat_template_kwargs = dict(
                extra_body.get("chat_template_kwargs") or {}
            )
            chat_template_kwargs.update(
                dict(override["chat_template_kwargs"])
            )
            extra_body["chat_template_kwargs"] = chat_template_kwargs
    if extra_body:
        request_kwargs["extra_body"] = extra_body
    return request_kwargs


def install_chat_router_patch(
    node_request_overrides: dict[str, dict[str, Any]] | None = None,
) -> Any:
    """Route each concurrent graph call to its context-local tracker."""

    from langchain_openai import ChatOpenAI

    original = ChatOpenAI._agenerate
    original_create_chat_result = ChatOpenAI._create_chat_result
    frozen_overrides = {
        str(node): {
            **dict(override),
            "chat_template_kwargs": dict(
                override.get("chat_template_kwargs") or {}
            ),
        }
        for node, override in (node_request_overrides or {}).items()
    }

    async def instrumented(
        model: Any,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        tracker = _ACTIVE_TRACKER.get()
        if tracker is None:
            raise RuntimeError("ODR ChatCompletion has no active ACCL tracker")
        metadata = dict(getattr(run_manager, "metadata", {}) or {})
        node = str(metadata.get("langgraph_node") or "unknown")
        request_kwargs = _request_kwargs_with_node_override(
            model, dict(kwargs), frozen_overrides.get(node)
        )
        call = await tracker.prepare(
            model, messages, stop, run_manager, dict(request_kwargs)
        )
        extra_body = dict(request_kwargs.get("extra_body") or {})
        extra_body.update(
            {
                "kv_transfer_params": call["kv_transfer_params"],
                "request_id": call["request_id"],
            }
        )
        request_kwargs["extra_body"] = extra_body
        try:
            result = await original(
                model,
                messages,
                stop=stop,
                run_manager=run_manager,
                **request_kwargs,
            )
            await tracker.finish(call, result)
        except BaseException as error:
            tracker.fail(call, error)
            cleanup = getattr(tracker, "cleanup", None)
            if cleanup is not None:
                cause = (
                    "cancel"
                    if isinstance(error, asyncio.CancelledError)
                    else "error"
                )
                await cleanup(cause=cause, source="chat_router")
            raise
        return result

    def create_chat_result_with_kv_telemetry(
        model: Any,
        response: Any,
        generation_info: dict[str, Any] | None = None,
    ) -> Any:
        result = original_create_chat_result(model, response, generation_info)
        if isinstance(response, dict):
            kv_transfer_params = response.get("kv_transfer_params")
        else:
            kv_transfer_params = getattr(response, "kv_transfer_params", None)
            if kv_transfer_params is None and hasattr(response, "model_dump"):
                kv_transfer_params = response.model_dump().get("kv_transfer_params")
        if kv_transfer_params is None:
            return result
        telemetry = dict(kv_transfer_params)
        result.llm_output = dict(result.llm_output or {})
        result.llm_output["kv_transfer_params"] = telemetry
        for generation in result.generations:
            generation.generation_info = dict(generation.generation_info or {})
            generation.generation_info["kv_transfer_params"] = telemetry
        return result

    ChatOpenAI._agenerate = instrumented
    ChatOpenAI._create_chat_result = create_chat_result_with_kv_telemetry

    def restore() -> None:
        ChatOpenAI._agenerate = original
        ChatOpenAI._create_chat_result = original_create_chat_result

    return restore


def _max_active_workflows(rows: list[dict[str, Any]]) -> int:
    points: list[tuple[float, int, str]] = []
    for row in rows:
        workflow_id = str(row["workflow_id"])
        points.append((float(row["submit_mono"]), 1, workflow_id))
        points.append((float(row["finish_mono"]), -1, workflow_id))
    active = Counter()
    maximum = 0
    for _, delta, workflow_id in sorted(
        points, key=lambda item: (item[0], item[1])
    ):
        active[workflow_id] += delta
        if active[workflow_id] <= 0:
            del active[workflow_id]
        maximum = max(maximum, len(active))
    return maximum


def _retention_is_clear(snapshot: dict[str, Any]) -> bool:
    retention = snapshot.get("continuum_hard_retention_snapshot") or {}
    fields = (
        "active_retention_pointers",
        "active_recovery_pointers",
        "active_leases",
        "terminal_event_reservations",
        "active_soft_protections",
    )
    return all(int(retention.get(field, 0)) == 0 for field in fields)


def evaluate(
    workflows: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    telemetry: dict[str, Any],
    errors: list[dict[str, Any]],
    snapshot: dict[str, Any],
    final_reset: dict[str, Any],
    post_reset_snapshot: dict[str, Any],
) -> dict[str, Any]:
    workflow_count = len(workflows)
    nodes = Counter(str(row["node"]) for row in requests)
    terminal_updates = [
        row for row in requests if row.get("state_result") is not None
    ]
    scientific = snapshot.get("continuum_hard_scientific_status") or {}
    expected_node_mix = {
        "write_research_brief": 1,
        "supervisor": 3,
        "researcher": 9,
        "compress_research": 3,
        "final_report_generation": 1,
    }
    workflow_integrity = []
    for workflow in workflows:
        workflow_id = str(workflow["workflow_id"])
        rows = [
            row for row in requests if str(row["workflow_id"]) == workflow_id
        ]
        updates = [row for row in rows if row.get("state_result") is not None]
        workflow_integrity.append(
            len(rows) == 17
            and Counter(str(row["node"]) for row in rows) == expected_node_mix
            and len(updates) == 4
            and p4v._max_overlap(rows) >= 3
        )
    observations = list(
        snapshot.get("continuum_hard_admission_observations") or ()
    )
    pressure_request_ids = {
        str((row.get("probe") or {}).get("request_id"))
        for row in observations
        if row.get("actual_outcome") == "kv_blocked"
        and bool(
            ((row.get("probe") or {}).get("counterfactual") or {}).get(
                "kv_admission_flip"
            )
        )
    }
    events = list(snapshot.get("continuum_hard_lease_events") or ())
    checks = {
        "two_graphs_completed": workflow_count == 2
        and all(bool(row.get("final_report")) for row in workflows),
        "no_llm_errors": not errors,
        "call_count_exact": len(requests) == 17 * workflow_count,
        "node_mix_exact": nodes
        == {
            node: count * workflow_count
            for node, count in expected_node_mix.items()
        },
        "each_workflow_integrity_exact": all(workflow_integrity),
        "prompt_token_counts_exact": all(
            int(row["prompt_tokens_local"]) == int(row["input_tokens"])
            for row in requests
        ),
        "terminal_updates_exact": len(terminal_updates) == 4 * workflow_count
        and all(
            (row.get("state_result") or {}).get("status") == "released"
            for row in terminal_updates
        ),
        "cross_workflow_overlap": _max_active_workflows(requests) >= 2,
        "true_llm_concurrency": p4v._max_overlap(requests) >= 4,
        "request_ids_unique": len(
            {str(row["request_id"]) for row in requests}
        )
        == len(requests),
        "trace_ids_unique": len({str(row["trace_id"]) for row in requests})
        == len(requests),
        "multi_lease_pressure": int(
            telemetry["max_active_leases_from_events"]
        )
        >= 5,
        "scientific_status_valid": bool(scientific.get("valid")),
        "event_identity_exact": bool(events)
        and all(
            row.get("run_id") == RUN_ID and row.get("phase") == PHASE
            for row in events
        ),
        "observe_only_no_revocation": int(telemetry["revocations_applied"])
        == 0,
        "subset_enumeration_complete": int(
            telemetry["subset_enumeration_incomplete"]
        )
        == 0,
        "retention_clear_before_reset": _retention_is_clear(snapshot),
        "final_reset_succeeded": bool(final_reset.get("reset")),
        "retention_clear_after_reset": _retention_is_clear(
            post_reset_snapshot
        ),
        "kv_empty_after_reset": int(post_reset_snapshot.get("used_blocks", 0))
        == 0,
    }
    if not all(checks.values()):
        status = "HOLD_P4W_INTEGRITY"
    elif not pressure_request_ids:
        status = "HOLD_P4W_NO_ADMISSION_FLIP"
    else:
        status = "GO_P4W_ACTION_QUALIFICATION"
    return {
        "status": status,
        "integrity_passed": all(checks.values()),
        "checks": checks,
        "pressure_request_ids": sorted(pressure_request_ids),
        "advance_thresholds": {
            "min_unique_kv_blocked_admission_flip_requests": 1
        },
        "performance_claim_authorized": False,
        "claim_boundary": (
            "Two concurrent online ODR all-join workflows under observe-only "
            "ACCL; qualifies real multi-workflow pressure and admission "
            "opportunities only."
        ),
    }


def _workflow_config(workflow_id: str, callback: Any) -> dict[str, Any]:
    return {
        "callbacks": [callback],
        "configurable": {
            "thread_id": workflow_id,
            "max_structured_output_retries": 1,
            "allow_clarification": False,
            "max_concurrent_research_units": 3,
            "search_api": "none",
            "max_researcher_iterations": 2,
            "max_react_tool_calls": 3,
            "summarization_model": "openai:qwen3-8b",
            "summarization_model_max_tokens": 256,
            "research_model": "openai:qwen3-8b",
            "research_model_max_tokens": 512,
            "compression_model": "openai:qwen3-8b",
            "compression_model_max_tokens": 512,
            "final_report_model": "openai:qwen3-8b",
            "final_report_model_max_tokens": 1536,
            "max_content_length": 4000,
            "mcp_config": {
                "url": "http://127.0.0.1:18765",
                "tools": ["frozen_search", "frozen_fetch"],
                "auth_required": False,
            },
            "mcp_prompt": (
                "Live web search is disabled. Use frozen_search once, then "
                "frozen_fetch on a relevant document before any additional "
                "search. Search results contain metadata only. Call "
                "ResearchComplete after gathering enough evidence."
            ),
        },
    }


async def run_canary(server_url: str, run_dir: Path) -> dict[str, Any]:
    from langchain.chat_models import init_chat_model
    from langchain_core.callbacks import AsyncCallbackHandler

    sys.path.insert(0, str(p4v.ODR_ROOT / "src"))
    import open_deep_research.deep_researcher as dr

    class Callback(p4v.ToolTrace, AsyncCallbackHandler):
        pass

    async with p4v.ControlClient(server_url) as control:
        await control.get("/accl-control/health")
        reset = await control.post("/accl-control/reset-prefix-cache")
        if not reset.get("reset"):
            raise RuntimeError("prefix-cache reset failed")
        await control.get("/accl-control/snapshot")

        workflow_ids = [
            f"p4w-odr-{index}-{uuid.uuid4().hex[:12]}"
            for index in range(len(TASKS))
        ]
        trackers = [
            p4v.LeaseTracker(
                control,
                run_dir / f"accl_runtime_w{index}.jsonl",
                workflow_id,
                run_id=RUN_ID,
                phase=PHASE,
                request_prefix=f"p4w-w{index}",
            )
            for index, workflow_id in enumerate(workflow_ids)
        ]
        callbacks = [Callback() for _ in workflow_ids]
        restore = install_chat_router_patch()
        original_date = dr.get_today_str
        original_lead = dr.lead_researcher_prompt
        original_final = dr.final_report_generation_prompt
        dr.get_today_str = lambda: "Sun Aug 3, 2026"
        dr.lead_researcher_prompt += (
            "\nFor comparison tasks, emit every independent ConductResearch "
            "call in the same response immediately after think_tool returns. "
            "Do not narrate the plan."
        )
        dr.final_report_generation_prompt += (
            "\nHard output constraint: write 600 to 800 words, prioritize the "
            "supplied evidence, include the conclusion and sources before "
            "stopping, and do not exceed the requested length."
        )
        dr.configurable_model = init_chat_model(
            "openai:qwen3-8b",
            temperature=0.0,
            seed=p4v.SEED,
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="local-accl",
            configurable_fields=("model", "max_tokens", "api_key"),
        )

        async def invoke_one(index: int) -> dict[str, Any]:
            if index:
                await asyncio.sleep(STAGGER_MS / 1000.0 * index)
            token = _ACTIVE_TRACKER.set(trackers[index])
            started = time.monotonic()
            try:
                graph_result = await dr.deep_researcher.ainvoke(
                    {"messages": [{"role": "user", "content": TASKS[index]}]},
                    _workflow_config(workflow_ids[index], callbacks[index]),
                )
            finally:
                _ACTIVE_TRACKER.reset(token)
            finished = time.monotonic()
            report = str(graph_result.get("final_report", ""))
            return {
                "workflow_id": workflow_ids[index],
                "task": TASKS[index],
                "wall_time_s": round(finished - started, 6),
                "final_report": report,
            }

        started = time.monotonic()
        try:
            outcomes = await asyncio.gather(
                *(invoke_one(index) for index in range(len(TASKS))),
                return_exceptions=True,
            )
            failures = [
                outcome
                for outcome in outcomes
                if isinstance(outcome, BaseException)
            ]
            if failures:
                raise RuntimeError("concurrent ODR workflow failed") from failures[0]
            workflows = [dict(outcome) for outcome in outcomes]
        finally:
            restore()
            dr.get_today_str = original_date
            dr.lead_researcher_prompt = original_lead
            dr.final_report_generation_prompt = original_final
        finished = time.monotonic()

        requests = sorted(
            [row for tracker in trackers for row in tracker.rows],
            key=lambda row: float(row["submit_mono"]),
        )
        for tracker, workflow_id in zip(trackers, workflow_ids, strict=True):
            for row in tracker.rows:
                row["workflow_id"] = workflow_id
        tool_events = []
        for callback, workflow_id in zip(callbacks, workflow_ids, strict=True):
            tool_events.extend(
                {**event, "workflow_id": workflow_id}
                for event in callback.events
            )
        errors = [error for tracker in trackers for error in tracker.errors]
        snapshot = await control.get("/accl-control/snapshot")
        telemetry = p4v.analyze_snapshot(snapshot)
        final_reset = await control.post("/accl-control/reset-prefix-cache")
        post_reset_snapshot = await control.get("/accl-control/snapshot")
        decision = evaluate(
            workflows,
            requests,
            telemetry,
            errors,
            snapshot,
            final_reset,
            post_reset_snapshot,
        )
        compact_workflows = [
            {
                **{key: value for key, value in row.items() if key != "final_report"},
                "final_report_chars": len(row["final_report"]),
                "final_report_preview": row["final_report"][:400],
            }
            for row in workflows
        ]
        return {
            "wall_time_s": round(finished - started, 6),
            "workflows": compact_workflows,
            "requests": requests,
            "tool_events": tool_events,
            "errors": errors,
            "telemetry": telemetry,
            "decision": decision,
            "initial_reset": reset,
            "final_reset": final_reset,
            "snapshot": snapshot,
            "post_reset_snapshot": post_reset_snapshot,
        }


def preflight(server_url: str, output_root: Path) -> dict[str, Any]:
    commit = p4v.odr_commit()
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "model_exists": p4v.MODEL_PATH.is_dir(),
        "odr_source_exists": (
            p4v.ODR_ROOT / "src/open_deep_research/deep_researcher.py"
        ).is_file(),
        "odr_commit_exact": commit == p4v.ODR_COMMIT,
        "frozen_mcp_exists": p4v.FROZEN_MCP_PATH.is_file(),
        "server_url_loopback": server_url.startswith("http://127.0.0.1:"),
        "two_distinct_tasks": len(TASKS) == 2 and len(set(TASKS)) == 2,
    }
    return {"passed": all(checks.values()), "checks": checks, "odr_commit": commit}


def execute(
    server_url: str, output_root: Path, command: str
) -> tuple[Path, dict[str, Any]]:
    check = preflight(server_url, output_root)
    if not check["passed"]:
        raise RuntimeError(f"P4w preflight failed: {check}")
    run_dir = output_root / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC)
    try:
        raw = asyncio.run(run_canary(server_url, run_dir))
    except BaseException as error:
        p4v._write_json(
            run_dir / "failure.json",
            {
                "exception_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finished = datetime.now(UTC)
    snapshot = raw.pop("snapshot")
    post_reset_snapshot = raw.pop("post_reset_snapshot")
    requests = raw.pop("requests")
    tool_events = raw.pop("tool_events")
    result = {
        "schema_version": "ml_ttl_p4w_odr_accl_multiworkflow_v1",
        "run_id": RUN_ID,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "command": command,
        "preflight": check,
        "config": {
            "server_url": server_url,
            "model_path": str(p4v.MODEL_PATH),
            "odr_root": str(p4v.ODR_ROOT),
            "odr_commit": p4v.ODR_COMMIT,
            "policy": p4v.POLICY,
            "subset_limit": p4v.SUBSET_LIMIT,
            "workflow_count": len(TASKS),
            "stagger_ms": STAGGER_MS,
            "tasks": list(TASKS),
            "seed": p4v.SEED,
        },
        **raw,
    }
    p4v._write_json(run_dir / "result.json", result)
    p4v._write_jsonl(run_dir / "requests.jsonl", requests)
    p4v._write_jsonl(run_dir / "tool_events.jsonl", tool_events)
    p4v._write_json(run_dir / "scheduler_snapshot.json", snapshot)
    p4v._write_json(run_dir / "post_reset_snapshot.json", post_reset_snapshot)
    (run_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    p4v._write_json(
        run_dir / "source_hashes.json",
        {
            p4v.source_hash_key(Path(__file__)): p4v._sha256(Path(__file__)),
            p4v.source_hash_key(Path(p4v.__file__)): p4v._sha256(Path(p4v.__file__)),
            p4v.source_hash_key(
                PROJECT_ROOT / "src/ml_ttl/accl_control_middleware.py"
            ): (
                p4v._sha256(
                    PROJECT_ROOT / "src/ml_ttl/accl_control_middleware.py"
                )
            ),
            p4v.source_hash_key(
                p4v.ODR_ROOT / "src/open_deep_research/deep_researcher.py"
            ): (
                p4v._sha256(
                    p4v.ODR_ROOT / "src/open_deep_research/deep_researcher.py"
                )
            ),
            p4v.source_hash_key(p4v.FROZEN_MCP_PATH): p4v._sha256(
                p4v.FROZEN_MCP_PATH
            ),
        },
    )
    return run_dir, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", default="http://127.0.0.1:8100")
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results/e1u"
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    check = preflight(args.server_url, args.output_root)
    if not args.execute:
        print(json.dumps(check, indent=2, sort_keys=True))
        raise SystemExit(0 if check["passed"] else 2)
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(args.server_url, args.output_root, command)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
