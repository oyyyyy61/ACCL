# E1 Canonical Trace Schema

## 1. Event definition

Each JSONL row represents one TTL decision after an LLM request finishes and
the outcome of the next logical reuse opportunity.

```json
{
  "schema_version": "ml_ttl_e1_event_v1",
  "event_id": "run:instance:turn-3",
  "dataset": "swebench_verified",
  "program_id": "django__django-12345",
  "repo": "django/django",
  "tool_name": "pytest",
  "turn_index": 3,
  "decision_time_s": 1710000000.1,
  "next_arrival_time_s": 1710000002.6,
  "duration_ms": 2500.0,
  "outcome": "reuse",
  "duration_origin": "measured_server_inter_request",
  "source_id": "e1_swebench_measured_bundle",
  "source_order": 1640000000.0,
  "features": {
    "problem_chars": 1840,
    "turn_index": 3,
    "action_chars": 42,
    "prior_gap_last_ms": 310.5
  },
  "action_hash": "sha256"
}
```

## 2. Required invariants

- `dataset` belongs to the SWE-Bench family.
- `event_id` is unique within a run.
- `reuse` rows have a finite positive `duration_ms`.
- `next_arrival_time_s > decision_time_s` when both are present.
- Main E1 rows use `measured_server_inter_request` provenance.
- Features contain scalar values available at `decision_time_s`.
- Raw command text is omitted; `action_hash` supports pairing checks.

## 3. Outcome semantics

| Outcome | Meaning | Brier use |
|---|---|---|
| `reuse` | A next request arrived and gap is observed | Included |
| `terminal` | Program ended after the decision | Preserved; excluded from E1 v2 |
| `cancelled` | Program was externally cancelled | Preserved; excluded from E1 v2 |
| `censored` | Observation ended before outcome | Preserved; excluded from E1 v2 |

E1 v2 estimates the gap distribution conditional on an observed reuse. A later
cure, discrete-hazard, or competing-risk model can incorporate terminal,
cancelled, and censored rows under a separately frozen estimand.

## 4. Scheduler/trajectory alignment

Measured bundles accept only assistant messages containing exactly one fenced
bash action. Scheduler arrivals and departures are paired by request ID. The
ordered request-ID sequence must exactly equal the trajectory response-ID
sequence, and the response count must equal the fenced-bash action count. Any
mismatch excludes the complete program and fails the confirmatory integrity
gate. Positional fallback and partial prefix alignment are prohibited.

## 5. Provenance values

| Value | Meaning | Main claim |
|---|---|---|
| `measured_server_inter_request` | Server finish to next server arrival | Eligible |
| `generated_lognormal_replay` | Seeded Continuum replay delay | Ineligible |

Unknown provenance fails validation at the experiment gate.

## 6. Forbidden features

The validator rejects fields that expose the target or evaluator outcome:

```text
duration_ms, next_arrival_time_s, outcome, target,
patch, gold_patch, generated_patch, test_patch,
FAIL_TO_PASS, PASS_TO_PASS, eval_logs
```

The SWE-Bench problem statement and repository identity are available at task
start. Derived size features are allowed. Repository identity is also the main
split group and therefore never crosses train, validation, and test.
