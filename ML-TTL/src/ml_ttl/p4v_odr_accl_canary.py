"""Run an Open Deep Research control-flow canary through ACCL telemetry."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
MODEL_PATH = Path(
    os.environ.get("ACCL_MODEL_PATH", WORKSPACE_ROOT / "models/Qwen3-8B")
).expanduser()
ODR_ROOT = Path(
    os.environ.get(
        "ACCL_ODR_ROOT",
        WORKSPACE_ROOT / "third_party/open_deep_research",
    )
).expanduser()
VLLM_ROOT = Path(
    os.environ.get("ACCL_VLLM_ROOT", WORKSPACE_ROOT / "third_party/vllm")
).expanduser()
FROZEN_MCP_PATH = Path(
    os.environ.get(
        "ACCL_FROZEN_MCP_PATH",
        PROJECT_ROOT / "tools/p4z_frozen_mcp.py",
    )
).expanduser()
ODR_COMMIT = "d337ae32ed4ff8f4c6fbe192ba3bf1b2d6610799"
RUN_ID = "p4v_20260803_qwen3_8b_single_4090_odr_accl_observe_v2"
PHASE = "p4v-odr-observe"
POLICY = "observe_selective_v1"
SUBSET_LIMIT = 6
SUPERVISOR_TTL_MS = 30_000.0
RESEARCHER_TTL_MS = 5_000.0
SINGLE_TTL_MS = 1_000.0
POST_ARRIVAL_CAP_MS = 1_000.0
SEED = 23
TASK = (
    "Compare lithium-ion, sodium-ion, and flow batteries for grid storage. "
    "Use separate research branches for each technology and compare technical "
    "fit, cost drivers, safety, maturity, and duration."
)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hash_key(path: Path) -> str:
    """Return a clone-location-independent source identity."""

    resolved = path.resolve()
    try:
        return resolved.relative_to(WORKSPACE_ROOT.resolve()).as_posix()
    except ValueError:
        return f"external/{resolved.name}"


def odr_commit() -> str:
    """Read the pinned ODR revision from Git or the vendored marker."""

    if (ODR_ROOT / ".git").is_dir():
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ODR_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    marker = ODR_ROOT / "VENDORED_COMMIT"
    return marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""


def _message_content(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return json.dumps(content, sort_keys=True, default=str)


def program_descriptor(
    node: str,
    messages: list[Any],
    workflow_id: str,
) -> tuple[str, bool, float, float]:
    """Map a LangGraph call to a prefix-continuation lease lineage."""

    if node in {"research_supervisor", "supervisor"}:
        return f"{workflow_id}:supervisor", True, 1.0, SUPERVISOR_TTL_MS
    if node == "researcher":
        topic = next(
            (
                _message_content(message)
                for message in messages
                if getattr(message, "type", "") in {"human", "user"}
            ),
            "missing-research-topic",
        )
        branch = hashlib.sha256(topic.encode()).hexdigest()[:12]
        return f"{workflow_id}:branch:{branch}", True, 1.0, RESEARCHER_TTL_MS
    marker = hashlib.sha256(
        f"{node}:{time.monotonic_ns()}".encode()
    ).hexdigest()[:12]
    return f"{workflow_id}:single:{node}:{marker}", False, 0.0, SINGLE_TTL_MS


def terminal_after_response(
    node: str,
    turn_index: int,
    tool_names: list[str],
    *,
    max_supervisor_iterations: int = 2,
    max_react_tool_calls: int = 3,
) -> bool:
    """Classify terminal state using only online response and budget state."""

    if node in {"research_supervisor", "supervisor"}:
        return (
            not tool_names
            or "ResearchComplete" in tool_names
            or turn_index + 1 > max_supervisor_iterations
        )
    if node == "researcher":
        return (
            not tool_names
            or "ResearchComplete" in tool_names
            or turn_index + 1 >= max_react_tool_calls
        )
    return True


def build_online_kv_params(
    *,
    program_id: str,
    program_order: int,
    turn_index: int,
    continuing: bool,
    node: str,
    ttl_ms: float,
    prompt_tokens: int,
    trace_file: str,
    run_id: str = RUN_ID,
    phase: str = PHASE,
) -> dict[str, Any]:
    """Build the hard-lease subset used by the current vLLM adapter."""

    from offload.core.continuum_ttl import build_continuum_kv_params

    total_turns = 64 if continuing else 1
    params = build_continuum_kv_params(
        program_id=program_id,
        program_order=program_order,
        turn_index=turn_index if continuing else 0,
        total_turns=total_turns,
        tool_name=node,
        ttl_ms=ttl_ms,
        mode="odr_accl_observe",
        trace_file=trace_file,
        ttl_decision={
            "source": "odr_online_topology",
            "node": node,
            "continuing_prefix_program": continuing,
        },
    )
    full_prompt_blocks = int(prompt_tokens) // 16
    if full_prompt_blocks <= 0:
        raise ValueError("hard lease requires at least one full prompt block")
    protection_enabled = continuing and not params["continuum_last_turn"]
    segment_id = f"continuum:{program_id}:turn-{turn_index}:prompt"
    intents = []
    if protection_enabled:
        intents.append(
            {
                "action": "keep_gpu_hard_leased",
                "segment_id": segment_id,
                "logical_block_ids": list(range(full_prompt_blocks)),
            }
        )
    critical_state = "critical_pending" if continuing else "unresolved"
    critical_weight = 1.0 if continuing else 0.0
    params.update(
        {
            "continuum_adapter": "current_vllm_v1",
            "continuum_cpu_connector_enabled": False,
            "continuum_arrival_claim_enabled": False,
            "continuum_arrival_claim_max_ms": 1000.0,
            "continuum_v6_mode_enabled": False,
            "continuum_program_priority_enabled": False,
            "continuum_hard_lease_enabled": True,
            "continuum_hard_lease_arrival_max_ms": POST_ARRIVAL_CAP_MS,
            "continuum_hard_lease_logical_ttl_ms": ttl_ms,
            "continuum_hard_lease_event_time_enabled": True,
            "continuum_hard_lease_initial_continuation_state": critical_state,
            "continuum_hard_lease_initial_continuation_latched": continuing,
            "continuum_hard_lease_critical_path_weight": critical_weight,
            "continuum_hard_admission_enabled": True,
            "continuum_hard_admission_policy": POLICY,
            "continuum_hard_admission_episode_min_attempts": 2,
            "continuum_hard_admission_episode_min_blocked_ms": 0.0,
            "continuum_hard_admission_subset_limit": SUBSET_LIMIT,
            "continuum_hard_lease_scope": "unitary_full_attention_decoder_v1",
            "kv_policy_scope": "hard_lease_only",
            "kv_segments": [
                {
                    "segment_id": segment_id,
                    "logical_block_range": [0, full_prompt_blocks],
                    "task_tier": "l0" if protection_enabled else "l1",
                    "ttl_state": "hard_leased" if protection_enabled else "ttl_invalid",
                    "ttl_duration": ttl_ms,
                }
            ],
            "kv_policy_intents": intents,
            "continuum_workflow_id": program_id,
            "offload_workflow_id": program_id,
            "offload_run_id": run_id,
            "offload_phase": phase,
            "offload_trace_file": trace_file,
            "offload_trace_id": (
                f"continuum:odr_accl_observe:{program_id}:turn-{turn_index}"
            ),
            "offload_lifecycle_accounting": False,
        }
    )
    return params


class ControlClient:
    def __init__(self, server_url: str) -> None:
        self.server_url = server_url.rstrip("/")
        self._client: Any = None

    async def __aenter__(self) -> ControlClient:
        import httpx

        self._client = httpx.AsyncClient(timeout=90.0)
        return self

    async def __aexit__(self, *_args: Any) -> None:
        await self._client.aclose()

    async def get(self, path: str) -> dict[str, Any]:
        response = await self._client.get(f"{self.server_url}{path}")
        response.raise_for_status()
        return dict(response.json())

    async def post(
        self, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        response = await self._client.post(
            f"{self.server_url}{path}", json=payload or {}
        )
        response.raise_for_status()
        return dict(response.json())

    async def tokenize(self, payload: dict[str, Any]) -> int:
        extra_body = dict(payload.get("extra_body") or {})
        chat_template_kwargs = payload.get("chat_template_kwargs")
        if chat_template_kwargs is None:
            chat_template_kwargs = extra_body.get("chat_template_kwargs")
        body = {
            "model": "qwen3-8b",
            "messages": payload["messages"],
            "tools": payload.get("tools"),
            "add_generation_prompt": True,
        }
        if chat_template_kwargs is not None:
            body["chat_template_kwargs"] = dict(chat_template_kwargs)
        result = await self.post("/tokenize", body)
        return int(result["count"])


class LeaseTracker:
    """Attach causal ACCL metadata to every ODR ChatCompletion request."""

    def __init__(
        self,
        control: ControlClient,
        trace_file: Path,
        workflow_id: str,
        *,
        run_id: str = RUN_ID,
        phase: str = PHASE,
        request_prefix: str = "p4v",
    ) -> None:
        self.control = control
        self.trace_file = trace_file
        self.workflow_id = workflow_id
        self.run_id = run_id
        self.phase = phase
        self.request_prefix = request_prefix
        self.lock = asyncio.Lock()
        self.program_turns: dict[str, int] = {}
        self.program_orders: dict[str, int] = {}
        self.rows: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.sequence = 0

    async def _prompt_tokens(
        self,
        model: Any,
        messages: list[Any],
        kwargs: dict[str, Any],
    ) -> int:
        payload = model._get_request_payload(messages, **kwargs)
        return await self.control.tokenize(payload)

    async def prepare(
        self,
        model: Any,
        messages: list[Any],
        stop: list[str] | None,
        run_manager: Any,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        metadata = dict(getattr(run_manager, "metadata", {}) or {})
        node = str(metadata.get("langgraph_node") or "unknown")
        program_id, continuing, weight, ttl_ms = program_descriptor(
            node, messages, self.workflow_id
        )
        async with self.lock:
            self.sequence += 1
            sequence = self.sequence
            if program_id not in self.program_orders:
                self.program_orders[program_id] = len(self.program_orders)
            turn_index = self.program_turns.get(program_id, 0)
            self.program_turns[program_id] = turn_index + 1
            program_order = self.program_orders[program_id]
        prompt_kwargs = dict(kwargs)
        if stop is not None:
            prompt_kwargs["stop"] = stop
        prompt_tokens = await self._prompt_tokens(model, messages, prompt_kwargs)
        submit_mono = time.monotonic()
        params = build_online_kv_params(
            program_id=program_id,
            program_order=program_order,
            turn_index=turn_index if continuing else 0,
            continuing=continuing,
            node=node,
            ttl_ms=ttl_ms,
            prompt_tokens=prompt_tokens,
            trace_file=str(self.trace_file),
            run_id=self.run_id,
            phase=self.phase,
        )
        params["continuum_client_submit_mono"] = submit_mono
        return {
            "sequence": sequence,
            "node": node,
            "program_id": program_id,
            "program_order": program_order,
            "turn_index": turn_index if continuing else 0,
            "continuing": continuing,
            "critical_path_weight": weight,
            "ttl_ms": ttl_ms,
            "prompt_tokens_local": prompt_tokens,
            "submit_mono": submit_mono,
            "request_id": f"{self.request_prefix}-{sequence:04d}",
            "trace_id": params["offload_trace_id"],
            "metadata": {
                key: str(value)
                for key, value in metadata.items()
                if key.startswith("langgraph_")
            },
            "kv_transfer_params": params,
        }

    async def finish(self, call: dict[str, Any], result: Any) -> None:
        finished_mono = time.monotonic()
        generation = result.generations[0]
        message = generation.message
        tool_names = [str(row.get("name")) for row in message.tool_calls]
        terminal = terminal_after_response(
            call["node"], call["turn_index"], tool_names
        )
        state_result: dict[str, Any] | None = None
        state_event_mono: float | None = None
        if call["continuing"] and terminal:
            state_event_mono = time.monotonic()
            state_result = await self.control.post(
                "/accl-control/continuation-state",
                {
                    "run_id": self.run_id,
                    "phase": self.phase,
                    "workflow_id": call["program_id"],
                    "expected_child_turn_index": call["turn_index"] + 1,
                    "state": "terminal_confirmed",
                    "event_mono": state_event_mono,
                    "critical_path_weight": 0.0,
                },
            )
        usage = message.usage_metadata or {}
        finish_reason = (generation.generation_info or {}).get("finish_reason")
        self.rows.append(
            {
                **{
                    key: value
                    for key, value in call.items()
                    if key != "kv_transfer_params"
                },
                "finish_mono": finished_mono,
                "wall_ms": round(
                    (finished_mono - float(call["submit_mono"])) * 1000.0, 6
                ),
                "input_tokens": int(usage.get("input_tokens", 0) or 0),
                "output_tokens": int(usage.get("output_tokens", 0) or 0),
                "finish_reason": finish_reason,
                "tool_names": tool_names,
                "online_terminal": terminal,
                "state_event_mono": state_event_mono,
                "state_result": state_result,
            }
        )

    def fail(self, call: dict[str, Any], error: BaseException) -> None:
        self.errors.append(
            {
                "sequence": call["sequence"],
                "node": call["node"],
                "program_id": call["program_id"],
                "exception_type": type(error).__name__,
                "message": str(error),
            }
        )


def install_chat_patch(tracker: LeaseTracker) -> Any:
    """Patch ChatOpenAI for the lifetime of one isolated canary process."""

    from langchain_openai import ChatOpenAI

    original = ChatOpenAI._agenerate

    async def instrumented(
        model: Any,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        call = await tracker.prepare(
            model, messages, stop, run_manager, dict(kwargs)
        )
        request_kwargs = dict(kwargs)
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
        except BaseException as error:
            tracker.fail(call, error)
            raise
        await tracker.finish(call, result)
        return result

    ChatOpenAI._agenerate = instrumented

    def restore() -> None:
        ChatOpenAI._agenerate = original

    return restore


class ToolTrace:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.starts: dict[str, float] = {}
        self.names: dict[str, str | None] = {}

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        _input: str,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **_kwargs: Any,
    ) -> None:
        now = time.monotonic()
        key = str(run_id)
        self.starts[key] = now
        self.names[key] = (serialized or {}).get("name")
        self.events.append(
            {
                "event": "tool_start",
                "run_id": key,
                "parent_run_id": str(parent_run_id),
                "tool_name": self.names[key],
                "mono": now,
            }
        )

    async def on_tool_end(
        self,
        _output: Any,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **_kwargs: Any,
    ) -> None:
        now = time.monotonic()
        key = str(run_id)
        self.events.append(
            {
                "event": "tool_end",
                "run_id": key,
                "parent_run_id": str(parent_run_id),
                "tool_name": self.names.get(key),
                "mono": now,
                "duration_ms": round(
                    (now - self.starts.get(key, now)) * 1000.0, 6
                ),
            }
        )


def _max_overlap(rows: list[dict[str, Any]]) -> int:
    points = []
    for row in rows:
        points.append((float(row["submit_mono"]), 1))
        points.append((float(row["finish_mono"]), -1))
    active = maximum = 0
    for _, delta in sorted(points, key=lambda item: (item[0], item[1])):
        active += delta
        maximum = max(maximum, active)
    return maximum


def analyze_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    events = list(snapshot.get("continuum_hard_lease_events") or ())
    observations = list(
        snapshot.get("continuum_hard_admission_observations") or ()
    )
    probes = [dict(row.get("probe") or {}) for row in observations]
    comparable = []
    mixed = []
    divergences = []
    for probe in probes:
        counterfactual = probe.get("counterfactual") or {}
        if not (
            bool(probe.get("subset_enumeration_complete"))
            and bool(counterfactual.get("kv_admission_flip"))
        ):
            continue
        comparable.append(probe)
        feasible = [
            subset
            for subset in probe.get("subset_counterfactuals") or ()
            if bool((subset.get("counterfactual") or {}).get("kv_admission_flip"))
        ]
        losses = {
            (
                int(subset.get("confirmed_pending_lease_count", 0)),
                int(subset.get("critical_pending_lease_count", 0)),
                float(subset.get("critical_path_weight", 0.0)),
            )
            for subset in feasible
        }
        if losses and (0, 0, 0.0) in losses and any(
            loss != (0, 0, 0.0) for loss in losses
        ):
            mixed.append(probe)
        ttl_ids = tuple(probe.get("ttl_value_selected_subset_lease_ids") or ())
        critical_ids = tuple(
            probe.get("critical_path_selected_subset_lease_ids") or ()
        )
        if ttl_ids and critical_ids and ttl_ids != critical_ids:
            divergences.append(probe)
    active_lease_ids: set[str] = set()
    maximum = 0
    for event in events:
        lease_id = str(event.get("lease_id") or "")
        if not lease_id:
            continue
        if event.get("event_type") == "acquired":
            active_lease_ids.add(lease_id)
        elif event.get("event_type") == "terminal":
            active_lease_ids.discard(lease_id)
        maximum = max(maximum, len(active_lease_ids))
    blocking_gates = Counter()
    for probe in probes:
        gates = (probe.get("counterfactual") or {}).get(
            "blocking_gates_now"
        ) or ["none"]
        blocking_gates.update(str(gate) for gate in gates)
    return {
        "lease_events": len(events),
        "admission_observations": len(observations),
        "admission_probes": len(probes),
        "selector_comparable_actions": len(comparable),
        "mixed_selector_actions": len(mixed),
        "v3_v4_divergences": len(divergences),
        "subset_enumeration_incomplete": sum(
            not bool(probe.get("subset_enumeration_complete")) for probe in probes
        ),
        "max_active_leases_from_events": maximum,
        "revocations_applied": sum(
            bool(probe.get("revocation_applied")) for probe in probes
        ),
        "progress_fallbacks": sum(
            bool(probe.get("progress_fallback_applied")) for probe in probes
        ),
        "admission_outcomes": dict(
            Counter(str(row.get("actual_outcome")) for row in observations)
        ),
        "blocking_reasons": dict(blocking_gates),
    }


def evaluate(
    requests: list[dict[str, Any]],
    graph_result: dict[str, Any],
    telemetry: dict[str, Any],
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    nodes = Counter(str(row["node"]) for row in requests)
    terminal_updates = [
        row for row in requests if row.get("state_result") is not None
    ]
    checks = {
        "graph_completed": bool(graph_result.get("final_report")),
        "no_llm_errors": not errors,
        "call_count_exact": len(requests) == 17,
        "node_mix_exact": nodes
        == {
            "write_research_brief": 1,
            "supervisor": 3,
            "researcher": 9,
            "compress_research": 3,
            "final_report_generation": 1,
        },
        "prompt_token_counts_exact": all(
            int(row["prompt_tokens_local"]) == int(row["input_tokens"])
            for row in requests
        ),
        "terminal_updates_exact": len(terminal_updates) == 4
        and all(
            (row.get("state_result") or {}).get("status")
            in {"released", "missing"}
            for row in terminal_updates
        ),
        "true_llm_fanout": _max_overlap(requests) >= 3,
        "multi_lease_pressure": int(
            telemetry["max_active_leases_from_events"]
        )
        >= 3,
        "observe_only_no_revocation": int(telemetry["revocations_applied"]) == 0,
        "subset_enumeration_complete": int(
            telemetry["subset_enumeration_incomplete"]
        )
        == 0,
    }
    if not all(checks.values()):
        status = "HOLD_P4V_INTEGRITY_OR_PRESSURE"
    elif int(telemetry["selector_comparable_actions"]) < 10:
        status = "HOLD_P4V_SELECTOR_OPPORTUNITY"
    elif (
        int(telemetry["mixed_selector_actions"]) < 5
        or int(telemetry["v3_v4_divergences"]) < 3
    ):
        status = "HOLD_P4V_ODR_ALL_JOIN_COVERAGE"
    else:
        status = "GO_P4V_PAIRED_ACCL"
    return {
        "status": status,
        "integrity_passed": all(checks.values()),
        "checks": checks,
        "advance_thresholds": {
            "min_selector_comparable_actions": 10,
            "min_mixed_selector_actions": 5,
            "min_v3_v4_divergences": 3,
        },
        "performance_claim_authorized": False,
        "claim_boundary": (
            "One online ODR all-join workflow under observe-only ACCL pressure; "
            "qualifies control flow and selector opportunities only."
        ),
    }


async def run_canary(server_url: str, run_dir: Path) -> dict[str, Any]:
    from langchain.chat_models import init_chat_model
    from langchain_core.callbacks import AsyncCallbackHandler
    sys.path.insert(0, str(ODR_ROOT / "src"))
    import open_deep_research.deep_researcher as dr

    class Callback(ToolTrace, AsyncCallbackHandler):
        pass

    workflow_id = f"p4v-odr-{uuid.uuid4().hex[:12]}"
    async with ControlClient(server_url) as control:
        await control.get("/accl-control/health")
        reset = await control.post("/accl-control/reset-prefix-cache")
        if not reset.get("reset"):
            raise RuntimeError("prefix-cache reset failed")
        await control.get("/accl-control/snapshot")
        tracker = LeaseTracker(
            control,
            run_dir / "accl_runtime.jsonl",
            workflow_id,
        )
        restore = install_chat_patch(tracker)
        callback = Callback()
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
            seed=SEED,
            base_url=f"{server_url.rstrip('/')}/v1",
            api_key="local-accl",
            configurable_fields=("model", "max_tokens", "api_key"),
        )
        config = {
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
        started = time.monotonic()
        try:
            graph_result = await dr.deep_researcher.ainvoke(
                {"messages": [{"role": "user", "content": TASK}]},
                config,
            )
        finally:
            restore()
            dr.get_today_str = original_date
            dr.lead_researcher_prompt = original_lead
            dr.final_report_generation_prompt = original_final
        finished = time.monotonic()
        snapshot = await control.get("/accl-control/snapshot")
        final_reset = await control.post("/accl-control/reset-prefix-cache")
        telemetry = analyze_snapshot(snapshot)
        decision = evaluate(tracker.rows, graph_result, telemetry, tracker.errors)
        return {
            "workflow_id": workflow_id,
            "wall_time_s": round(finished - started, 6),
            "requests": tracker.rows,
            "tool_events": callback.events,
            "errors": tracker.errors,
            "telemetry": telemetry,
            "decision": decision,
            "final_report_chars": len(str(graph_result.get("final_report", ""))),
            "final_report_preview": str(graph_result.get("final_report", ""))[:400],
            "final_reset": final_reset,
            "snapshot": snapshot,
        }


def preflight(server_url: str, output_root: Path) -> dict[str, Any]:
    commit = odr_commit()
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "model_exists": MODEL_PATH.is_dir(),
        "odr_source_exists": (
            ODR_ROOT / "src/open_deep_research/deep_researcher.py"
        ).is_file(),
        "odr_commit_exact": commit == ODR_COMMIT,
        "frozen_mcp_exists": FROZEN_MCP_PATH.is_file(),
        "server_url_loopback": server_url.startswith("http://127.0.0.1:"),
    }
    return {"passed": all(checks.values()), "checks": checks, "odr_commit": commit}


def execute(
    server_url: str,
    output_root: Path,
    command: str,
) -> tuple[Path, dict[str, Any]]:
    check = preflight(server_url, output_root)
    if not check["passed"]:
        raise RuntimeError(f"P4v preflight failed: {check}")
    run_dir = output_root / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC)
    try:
        raw = asyncio.run(run_canary(server_url, run_dir))
    except BaseException as error:
        _write_json(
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
    requests = raw.pop("requests")
    tool_events = raw.pop("tool_events")
    result = {
        "schema_version": "ml_ttl_p4v_odr_accl_observe_v1",
        "run_id": RUN_ID,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "command": command,
        "preflight": check,
        "config": {
            "server_url": server_url,
            "model_path": str(MODEL_PATH),
            "odr_root": str(ODR_ROOT),
            "odr_commit": ODR_COMMIT,
            "policy": POLICY,
            "subset_limit": SUBSET_LIMIT,
            "supervisor_ttl_ms": SUPERVISOR_TTL_MS,
            "researcher_ttl_ms": RESEARCHER_TTL_MS,
            "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
            "task": TASK,
            "seed": SEED,
        },
        **raw,
    }
    _write_json(run_dir / "result.json", result)
    _write_jsonl(run_dir / "requests.jsonl", requests)
    _write_jsonl(run_dir / "tool_events.jsonl", tool_events)
    _write_json(run_dir / "scheduler_snapshot.json", snapshot)
    (run_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    _write_json(
        run_dir / "source_hashes.json",
        {
            source_hash_key(Path(__file__)): _sha256(Path(__file__)),
            source_hash_key(
                PROJECT_ROOT / "src/ml_ttl/accl_control_middleware.py"
            ): _sha256(
                PROJECT_ROOT / "src/ml_ttl/accl_control_middleware.py"
            ),
            source_hash_key(
                ODR_ROOT / "src/open_deep_research/deep_researcher.py"
            ): _sha256(
                ODR_ROOT / "src/open_deep_research/deep_researcher.py"
            ),
            source_hash_key(FROZEN_MCP_PATH): _sha256(FROZEN_MCP_PATH),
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
