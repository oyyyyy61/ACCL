"""Planner gap, retrieval, postprocess, and branch task helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from collections import Counter
from functools import lru_cache
from offload.benchmarks.dag_policy.workloads import load_agentrix_workload_records
from pathlib import Path
from typing import Any
from offload.benchmarks.langgraph.models import LangGraphState


def run_planner_gap(
    *,
    args: argparse.Namespace,
    workflow: Any,
    state: LangGraphState,
    tokenizer: Any,
) -> dict[str, Any]:
    if args.planner_gap_source == "local_retrieval":
        return run_local_retrieval(args, workflow, state)
    if args.planner_gap_source == "dag_postprocess":
        return run_dag_postprocess(workflow, state, tokenizer)
    if args.planner_gap_source == "command":
        return run_command_gap(args, workflow, state)
    raise ValueError(f"unsupported planner gap source: {args.planner_gap_source}")


def planner_gap_trace_source(args: argparse.Namespace) -> str:
    if args.planner_gap_source == "command":
        return "command_tool"
    return args.planner_gap_source


def run_local_retrieval(
    args: argparse.Namespace,
    workflow: Any,
    state: LangGraphState,
) -> dict[str, Any]:
    started = time.perf_counter()
    planner_output = state.get("outputs_by_node", {}).get("planner", "")
    first_branch = next(node for node in workflow.nodes if node.node_type == "branch")
    query = f"{planner_output}\n{first_branch.segment_text}"
    query_terms = tokenize_for_retrieval(query)
    query_counts = Counter(query_terms)
    scores: dict[str, tuple[int, int, str]] = {}
    corpus = prepare_retrieval_index(Path(args.dataset), args.retrieval_corpus_limit)
    repeat = max(1, args.retrieval_repeat)
    final_repeat_index = repeat - 1
    for item_id, byte_count, text_hash, term_counts in corpus:
        score = sum(
            query_count * term_counts.get(term, 0)
            for term, query_count in query_counts.items()
        )
        payload_hash = hashlib.sha256(
            f"{final_repeat_index}:{item_id}:{text_hash}".encode("utf-8")
        ).hexdigest()
        scores[item_id] = (score * repeat, byte_count, payload_hash)
    top = sorted(scores.items(), key=lambda item: (-item[1][0], item[0]))[
        : max(1, args.retrieval_top_k)
    ]
    top_ids = [item_id for item_id, _ in top]
    result_text = "\n".join(
        f"{item_id}:{score}:{byte_count}:{payload_hash}"
        for item_id, (score, byte_count, payload_hash) in top
    )
    result_hash = hashlib.sha256(result_text.encode("utf-8")).hexdigest()
    ended = time.perf_counter()
    return {
        "tool_kind": "local_lexical_retrieval",
        "query_hash": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "query_terms": len(query_terms),
        "top_k": max(1, args.retrieval_top_k),
        "top_k_ids": top_ids,
        "result_hash": result_hash,
        "result_bytes": len(result_text.encode("utf-8")),
        "corpus_size": len(corpus),
        "repeat": repeat,
        "wall_ms": round((ended - started) * 1000, 3),
    }


def prepare_retrieval_index(
    path: Path,
    limit: int,
) -> tuple[tuple[str, int, str, Counter[str]], ...]:
    return load_retrieval_index(str(path.resolve()), int(limit))


@lru_cache(maxsize=8)
def load_retrieval_index(
    path_string: str,
    limit: int,
) -> tuple[tuple[str, int, str, Counter[str]], ...]:
    return tuple(
        (
            item_id,
            len(text.encode("utf-8")),
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            Counter(tokenize_for_retrieval(text)),
        )
        for item_id, text in load_retrieval_corpus(Path(path_string), limit)
    )


def load_retrieval_corpus(path: Path, limit: int) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    if path.is_dir():
        records = load_agentrix_workload_records(
            path,
            min_subtasks=1,
            excluded_agencybench_index=None,
        )
        for source_index, record in records[: max(1, limit)]:
            text = json.dumps(record, ensure_ascii=False, sort_keys=True)
            rows.append((str(record.get("task_id") or source_index), text))
        if not rows:
            raise RuntimeError(f"empty retrieval corpus: {path}")
        return rows

    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            text = json.dumps(record, ensure_ascii=False, sort_keys=True)
            rows.append((str(record.get("task_id") or index), text))
            if len(rows) >= limit:
                break
    if not rows:
        raise RuntimeError(f"empty retrieval corpus: {path}")
    return rows


def tokenize_for_retrieval(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+", text.lower())


def run_dag_postprocess(
    workflow: Any,
    state: LangGraphState,
    tokenizer: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    planner_output = state.get("outputs_by_node", {}).get("planner", "")
    tasks = build_branch_tasks(workflow, state, tokenizer)
    token_counts = {
        node_id: len(tokenizer.encode(task, add_special_tokens=False))
        for node_id, task in tasks.items()
    }
    ready_queue = sorted(tasks)
    payload = json.dumps(
        {
            "planner_output": planner_output,
            "tasks": tasks,
            "ready_queue": ready_queue,
            "token_counts": token_counts,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    ended = time.perf_counter()
    return {
        "tool_kind": "dag_postprocess",
        "branch_tasks": len(tasks),
        "ready_queue": ready_queue,
        "token_counts": token_counts,
        "result_hash": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "result_bytes": len(payload.encode("utf-8")),
        "wall_ms": round((ended - started) * 1000, 3),
    }


def run_command_gap(
    args: argparse.Namespace,
    workflow: Any,
    state: LangGraphState,
) -> dict[str, Any]:
    if not args.planner_gap_command:
        raise RuntimeError("--planner-gap-command is required for command gap source")
    started = time.perf_counter()
    env_payload = {
        "planner_output_hash": hashlib.sha256(
            state.get("outputs_by_node", {}).get("planner", "").encode("utf-8")
        ).hexdigest(),
        "shared_token_count": workflow.shared_token_count,
        "branches": sum(1 for node in workflow.nodes if node.node_type == "branch"),
    }
    completed = subprocess.run(
        args.planner_gap_command,
        shell=True,
        check=False,
        capture_output=True,
        text=False,
        timeout=args.planner_gap_command_timeout_s,
        input=json.dumps(env_payload).encode("utf-8"),
    )
    ended = time.perf_counter()
    metadata = {
        "tool_kind": "command_tool",
        "command": args.planner_gap_command,
        "exit_code": completed.returncode,
        "stdout_bytes": len(completed.stdout or b""),
        "stderr_bytes": len(completed.stderr or b""),
        "output_hash": hashlib.sha256(
            (completed.stdout or b"") + b"\0" + (completed.stderr or b"")
        ).hexdigest(),
        "wall_ms": round((ended - started) * 1000, 3),
    }
    if completed.returncode != 0:
        raise RuntimeError(f"planner gap command failed: {metadata}")
    return metadata


def build_branch_tasks(
    workflow: Any,
    state: LangGraphState,
    tokenizer: Any,
) -> dict[str, str]:
    planner_hash = hashlib.sha256(
        state.get("outputs_by_node", {}).get("planner", "").encode("utf-8")
    ).hexdigest()
    tasks = {}
    for node in workflow.nodes:
        if node.node_type != "branch":
            continue
        token_count = len(tokenizer.encode(node.segment_text, add_special_tokens=False))
        tasks[node.node_id] = (
            f"planner={planner_hash[:12]} node={node.node_id} "
            f"segment_tokens={token_count}"
        )
    return tasks
