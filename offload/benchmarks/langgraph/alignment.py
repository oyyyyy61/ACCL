"""Original-prompt and DAG-output alignment evaluation."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from offload.benchmarks.agentrix_dag_adapter import (
    FINAL_ANSWER_CONTRACT,
    build_original_vs_dag_output_guardrail,
    build_workflow,
    build_workflow_input_fidelity_audit,
    render_dag_prompt,
    render_original_agentrix_prompt,
    text_digest,
)
from offload.benchmarks.dag_policy.config import build_llm_kwargs
from offload.benchmarks.dag_policy.guardrails import (
    build_final_accuracy_guardrail,
    output_digest_by_node,
)
from offload.benchmarks.dag_policy.models import DAGNode
from offload.benchmarks.dag_policy.phase_runner import run_one
from offload.benchmarks.dag_policy.request_utils import trim_prompt_to_token_budget
from offload.benchmarks.dag_policy.runtime_utils import (
    run_warmup,
    shutdown_llm,
)
from offload.benchmarks.dag_policy.workloads import load_agentrix_workload_records
from pathlib import Path
from typing import TYPE_CHECKING, Any
from offload.benchmarks.langgraph.tracing import read_jsonl
from offload.integrations.vllm_compat import reset_prefix_cache

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def run_alignment_only_benchmark(
    *,
    args: argparse.Namespace,
    LLM: type[LLM],
    SamplingParams: type[SamplingParams],
    tokenizer: Any,
    output_path: Path,
) -> None:
    records = load_agentrix_workload_records(
        Path(args.dataset),
        min_subtasks=args.min_subtasks,
        excluded_agencybench_index=None,
    )
    if args.sample_index < 0 or args.sample_index >= len(records):
        raise SystemExit(
            f"sample index {args.sample_index} is outside 0..{len(records) - 1}"
        )
    end_index = len(records) if args.full_dataset else args.sample_index + args.sample_count
    selected = [
        (source_index, record)
        for source_index, record in records
        if args.sample_index <= source_index < min(end_index, len(records))
    ]
    if not selected:
        raise SystemExit("no alignment cases selected")

    jsonl_path = Path(args.alignment_jsonl) if args.alignment_jsonl else output_path.with_suffix(".jsonl")
    completed = load_completed_alignment_indices(jsonl_path) if args.alignment_resume else set()
    cases: list[dict[str, Any]] = []
    if args.alignment_resume and jsonl_path.exists():
        cases.extend(read_jsonl(jsonl_path))

    llm = LLM(**build_llm_kwargs(args))
    sampling = SamplingParams(
        max_tokens=args.output_tokens,
        temperature=0.0,
        seed=0,
    )
    run_warmup(llm, sampling, args.warmup_runs)
    try:
        with jsonl_path.open("a", encoding="utf-8") as handle:
            for ordinal, (sample_index, record) in enumerate(selected, 1):
                if sample_index in completed:
                    continue
                case = run_alignment_only_case(
                    args=args,
                    llm=llm,
                    sampling=sampling,
                    tokenizer=tokenizer,
                    record=record,
                    sample_index=sample_index,
                )
                cases.append(case)
                handle.write(json.dumps(case, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    "ALIGNMENT_CASE "
                    + json.dumps(
                        {
                            "ordinal": ordinal,
                            "selected": len(selected),
                            "sample_index": sample_index,
                            "valid": case["final_accuracy_guardrail"][
                                "valid_final_accuracy_guardrail"
                            ],
                            "exact": case["original_vs_dag_output_guardrail"][
                                "exact_match"
                            ],
                            "semantic": case["original_vs_dag_output_guardrail"][
                                "semantic_equivalent"
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    finally:
        shutdown_llm(llm)

    aggregate = aggregate_alignment_cases(cases)
    result = {
        "benchmark": "agentrix_original_dag_alignment",
        "model": args.model,
        "dataset": args.dataset,
        "full_dataset": args.full_dataset,
        "sample_index": args.sample_index,
        "sample_count": args.sample_count,
        "selected_case_count": len(selected),
        "jsonl_path": str(jsonl_path),
        "output_tokens": args.output_tokens,
        "shared_tokens": args.shared_tokens,
        "branches": args.branches,
        "evaluator": args.original_dag_output_evaluator,
        "cases": cases,
        "aggregate": aggregate,
    }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"RESULT_JSON={output_path}")
    if args.strict_guardrails and not aggregate["valid_dataset_alignment"]:
        raise RuntimeError(
            "Dataset alignment failed: "
            + json.dumps(aggregate, ensure_ascii=False)
        )


def load_completed_alignment_indices(jsonl_path: Path) -> set[int]:
    if not jsonl_path.exists():
        return set()
    completed: set[int] = set()
    for row in read_jsonl(jsonl_path):
        sample_index = row.get("sample_index")
        if isinstance(sample_index, int):
            completed.add(sample_index)
    return completed


def run_alignment_only_case(
    *,
    args: argparse.Namespace,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    record: dict[str, Any],
    sample_index: int,
) -> dict[str, Any]:
    workflow = build_workflow(
        record=record,
        tokenizer=tokenizer,
        target_shared_tokens=args.shared_tokens,
        branches=args.branches,
    )
    original_reference = run_original_prompt_reference(
        llm=llm,
        sampling=sampling,
        tokenizer=tokenizer,
        record=record,
        args=args,
    )
    dag_reference = run_dag_alignment_reference(
        llm=llm,
        sampling=sampling,
        tokenizer=tokenizer,
        workflow=workflow,
        args=args,
    )
    semantic_evaluator = None
    if args.original_dag_output_evaluator == "llm_judge":
        semantic_evaluator = run_original_dag_equivalence_judge(
            llm=llm,
            sampling=sampling,
            record=record,
            original_output=original_reference["generated_text"],
            dag_output=dag_reference["outputs_by_node"].get("reviewer", ""),
            args=args,
        )
    original_vs_dag = build_original_vs_dag_output_guardrail(
        original_output=original_reference["generated_text"],
        dag_outputs_by_node=dag_reference["outputs_by_node"],
        semantic_evaluator=semantic_evaluator,
    )
    output_consistency = {
        "baseline_phase": "alignment_only",
        "valid_output_consistency": True,
        "not_applicable_reason": (
            "alignment-only compares original prompt output with DAG final output "
            "through original_vs_dag_output_guardrail"
        ),
        "failures": [],
        "phase_results": {},
    }
    case = {
        "sample_index": sample_index,
        "record_kind": classify_agentrix_record(record),
        "branches": args.branches,
        "shared_token_count": workflow.shared_token_count,
        "node_count": len(workflow.nodes),
        "dag_input_fidelity_audit": build_workflow_input_fidelity_audit(workflow),
        "original_prompt_reference": {
            key: value
            for key, value in original_reference.items()
            if key != "generated_text"
        },
        "dag_reference": {
            key: value
            for key, value in dag_reference.items()
            if key != "outputs_by_node"
        },
        "original_vs_dag_output_guardrail": original_vs_dag,
        "output_consistency_guardrail": output_consistency,
    }
    case["final_accuracy_guardrail"] = build_final_accuracy_guardrail(case)
    return case


def run_dag_alignment_reference(
    *,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    workflow: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    reset_prefix_cache(llm, reset_connector=True)
    outputs_by_node: dict[str, str] = {}
    metrics: list[dict[str, Any]] = []
    started = time.perf_counter()
    for node in workflow.nodes:
        prompt = render_dag_prompt(
            workflow=workflow,
            node=node,
            outputs_by_node=outputs_by_node,
            reviewer_source_only=True,
            reviewer_shared_prefix=args.dag_final_shared_prefix_reviewer,
            reviewer_shared_source=args.dag_final_shared_source_reviewer,
            branch_prompt_mode=args.dag_branch_prompt_mode,
            branch_compact_leading_chars=args.dag_branch_compact_leading_chars,
            branch_compact_constraint_chars=args.dag_branch_compact_constraint_chars,
        )
        prompt = trim_prompt_for_alignment(
            prompt,
            tokenizer,
            max_prompt_tokens=max(1, args.max_model_len - args.output_tokens),
        )
        metric, generated_text = run_one(
            "dag_alignment_reference",
            node,
            prompt,
            llm,
            sampling,
            kv_transfer_params=None,
        )
        outputs_by_node[node.node_id] = generated_text
        metrics.append(asdict(metric))
    wall_ms = (time.perf_counter() - started) * 1000
    return {
        "workflow_wall_ms": round(wall_ms, 3),
        "request_count": len(metrics),
        "requests": metrics,
        "outputs_by_node": outputs_by_node,
        "output_digest_by_node": output_digest_by_node(outputs_by_node),
    }


def classify_agentrix_record(record: dict[str, Any]) -> str:
    if "problem_statement" in record:
        return "swebench"
    if "subtask_count" in record:
        return "agencybench"
    if "domain" in record or "tools" in record:
        return "agentboard"
    if "agent" in record or "task_id" in record:
        return "appworld"
    return "generic"


def aggregate_alignment_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    guardrails = [case.get("original_vs_dag_output_guardrail") or {} for case in cases]
    final_guardrails = [case.get("final_accuracy_guardrail") or {} for case in cases]
    fidelity = [case.get("dag_input_fidelity_audit") or {} for case in cases]
    failures = [
        {
            "sample_index": case.get("sample_index"),
            "record_kind": case.get("record_kind"),
            "failures": (case.get("final_accuracy_guardrail") or {}).get(
                "failures", []
            ),
            "original_vs_dag_failures": (
                case.get("original_vs_dag_output_guardrail") or {}
            ).get("failures", []),
        }
        for case in cases
        if not (case.get("final_accuracy_guardrail") or {}).get(
            "valid_final_accuracy_guardrail"
        )
    ]
    by_kind: dict[str, dict[str, int]] = {}
    for case in cases:
        kind = str(case.get("record_kind", "unknown"))
        stats = by_kind.setdefault(
            kind,
            {
                "cases": 0,
                "valid_final_accuracy": 0,
                "original_dag_equivalent": 0,
                "exact_match": 0,
                "semantic_equivalent": 0,
            },
        )
        guardrail = case.get("original_vs_dag_output_guardrail") or {}
        final = case.get("final_accuracy_guardrail") or {}
        stats["cases"] += 1
        stats["valid_final_accuracy"] += int(
            bool(final.get("valid_final_accuracy_guardrail"))
        )
        stats["original_dag_equivalent"] += int(
            bool(guardrail.get("valid_original_dag_output_equivalence"))
        )
        stats["exact_match"] += int(bool(guardrail.get("exact_match")))
        stats["semantic_equivalent"] += int(bool(guardrail.get("semantic_equivalent")))
    return {
        "total_cases": total,
        "valid_dataset_alignment": total > 0
        and all(
            bool(guardrail.get("valid_final_accuracy_guardrail"))
            for guardrail in final_guardrails
        ),
        "valid_final_accuracy_cases": sum(
            1
            for guardrail in final_guardrails
            if guardrail.get("valid_final_accuracy_guardrail")
        ),
        "original_dag_equivalent_cases": sum(
            1
            for guardrail in guardrails
            if guardrail.get("valid_original_dag_output_equivalence")
        ),
        "exact_match_cases": sum(1 for guardrail in guardrails if guardrail.get("exact_match")),
        "normalized_match_cases": sum(
            1 for guardrail in guardrails if guardrail.get("normalized_match")
        ),
        "semantic_equivalent_cases": sum(
            1 for guardrail in guardrails if guardrail.get("semantic_equivalent")
        ),
        "valid_dag_input_fidelity_cases": sum(
            1 for audit in fidelity if audit.get("valid_dag_input_fidelity")
        ),
        "failure_count": len(failures),
        "failures": failures[:50],
        "by_record_kind": by_kind,
    }


def run_original_prompt_reference(
    *,
    llm: LLM,
    sampling: SamplingParams,
    tokenizer: Any,
    record: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    reset_prefix_cache(llm, reset_connector=True)
    original_prompt = render_original_agentrix_prompt(record)
    trimmed_prompt = trim_prompt_for_alignment(
        original_prompt,
        tokenizer,
        max_prompt_tokens=max(1, args.max_model_len - args.output_tokens),
    )
    node = DAGNode(
        node_id="original_prompt",
        agent_id="original_prompt",
        node_type="original",
        deps=(),
    )
    metric, generated_text = run_one(
        "original_prompt_reference",
        node,
        trimmed_prompt,
        llm,
        sampling,
        kv_transfer_params=None,
    )
    return {
        "prompt_tokens": metric.prompt_tokens,
        "cached_tokens": metric.cached_tokens,
        "computed_prompt_tokens": metric.computed_prompt_tokens,
        "e2e_latency_ms": metric.e2e_latency_ms,
        "output_tokens": metric.output_tokens,
        "generated_text": generated_text,
        "generated_text_digest": text_digest(generated_text),
    }


def trim_prompt_for_alignment(
    prompt: str,
    tokenizer: Any,
    max_prompt_tokens: int,
) -> str:
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= max_prompt_tokens:
        return prompt
    if FINAL_ANSWER_CONTRACT not in prompt:
        return trim_prompt_to_token_budget(prompt, tokenizer, max_prompt_tokens)

    marker = "\n\n[... middle of source task truncated for token budget ...]\n\n"
    marker_ids = tokenizer.encode(marker, add_special_tokens=False)
    if max_prompt_tokens <= len(marker_ids) + 2:
        return tokenizer.decode(token_ids[:max_prompt_tokens])

    tail_budget = min(
        max(128, max_prompt_tokens // 3),
        max_prompt_tokens - len(marker_ids) - 1,
    )
    head_budget = max_prompt_tokens - tail_budget - len(marker_ids)
    head_ids = token_ids[:head_budget]
    tail_ids = token_ids[-tail_budget:]
    return (
        tokenizer.decode(head_ids)
        + marker
        + tokenizer.decode(tail_ids)
    )


def run_original_dag_equivalence_judge(
    *,
    llm: LLM,
    sampling: SamplingParams,
    record: dict[str, Any],
    original_output: str,
    dag_output: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    reset_prefix_cache(llm, reset_connector=True)
    judge_sampling = copy.copy(sampling)
    judge_sampling.max_tokens = max(16, int(args.original_dag_judge_output_tokens))
    judge_sampling.extra_args = {}
    source_task = render_original_agentrix_prompt(record)
    judge_prompt = (
        "You are a strict benchmark equivalence evaluator.\n"
        "Decide whether OUTPUT_A and OUTPUT_B would receive the same task-level "
        "correctness judgment for SOURCE_TASK.\n"
        "Ignore wording, formatting, and ordering differences. Penalize missing "
        "requirements, contradictions, or materially different conclusions.\n"
        "Return JSON only with keys: equivalent, confidence, reason.\n\n"
        "SOURCE_TASK:\n"
        f"{source_task[:6000]}\n\n"
        "OUTPUT_A:\n"
        f"{original_output[:3000]}\n\n"
        "OUTPUT_B:\n"
        f"{dag_output[:3000]}\n\n"
        "JSON:"
    )
    started = time.perf_counter()
    outputs = llm.generate([judge_prompt], judge_sampling, use_tqdm=False)
    wall_ms = (time.perf_counter() - started) * 1000
    raw_text = "".join(completion.text for completion in outputs[0].outputs)
    parsed = parse_equivalence_judge_json(raw_text)
    equivalent = bool(parsed.get("equivalent")) if parsed else False
    confidence = parsed.get("confidence") if parsed else None
    return {
        "name": "llm_judge",
        "equivalent": equivalent,
        "confidence": confidence,
        "reason": parsed.get("reason", "") if parsed else "",
        "parse_ok": bool(parsed),
        "raw_text": raw_text[:1000],
        "latency_ms": round(wall_ms, 3),
    }


def parse_equivalence_judge_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.insert(0, text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}
