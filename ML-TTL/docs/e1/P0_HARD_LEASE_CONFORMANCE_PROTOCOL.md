# P0 Hard-Lease Conformance Protocol

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Stage: ACCL P0 baseline and instrumentation audit
- Protocol Version: `p0_hard_lease_conformance_v1`
- Frozen At: `2026-07-31T19:11:40+08:00`
- Evidence Cutoff: `2026-07-31`
- Parent Boundary: `ACCL_RESEARCH_HANDOFF_20260731.md`
- Planned Environment: CPU-only unit and scheduler conformance
- Current Status: frozen before implementation and execution

## 1. Purpose

This protocol tests the causal prerequisite of Admission-Critical Continuation
Leasing (ACCL): a continuation lease must hold real physical KV references that
are unavailable to allocation, and releasing a selected set of leases must be
able to change admission feasibility.

The gate precedes load calibration, policy tuning, GPU performance runs, and ML
training. Existing soft TTL eviction-priority results remain historical evidence
and do not satisfy this gate.

## 2. Frozen Claims and Evidence Levels

| Claim ID | Claim | Required evidence | Maximum status after P0 |
|---|---|---|---|
| P0-C1 | An active hard lease removes its physical blocks from the allocatable free pool. | Direct block-pool state transition and reference count checks. | Engineering conformance |
| P0-C2 | Releasing a lease returns exactly its marginally reclaimable physical blocks. | Free-block delta plus generation and ownership ledger checks. | Engineering conformance |
| P0-C3 | Releasing a selected lease set can flip an otherwise failed block allocation. | Same-state allocation attempt before and after release. | Allocator-level causal evidence |
| P0-C4 | Runtime revocation can flip a real waiting request from `KV_BLOCKED` to admitted on the next scheduling opportunity. | Scheduler blocking-reason trace and request lifecycle trace. | Scheduler-level causal evidence |
| P0-C5 | ACCL improves multi-workflow JCT under pressure. | Balanced prospective GPU experiment on fresh workflows. | Unaddressed by P0 |

P0-C1 through P0-C3 form the initial CPU gate. P0-C4 requires a later scheduler
integration gate. P0-C5 remains out of scope until the physical bottleneck audit
and oracle-headroom gate pass.

## 3. Mechanism Contract

Each physical block reference in a hard lease is bound to:

```text
(physical_slot, allocation_generation, lease_id, owner_request_id)
```

The implementation must satisfy these invariants:

1. Acquisition adds exactly one runtime reference per unique physical block and
   removes an idle cached block from the free queue.
2. A lease may cover only non-null blocks with reusable cached content and a
   live allocation generation.
3. Release performs a complete generation and ownership preflight before any
   reference count changes.
4. Releasing one of several overlapping leases may return zero physical blocks.
5. For a selected set `S`, marginal reclaimability is computed jointly:

   ```text
   M(S) = count(block b where selected_lease_refs(S, b) == current_ref_cnt(b))
   ```

6. Active request references and unselected lease references reduce `M(S)`.
7. Expiry, cancellation, admission release, and repeated release are bounded and
   idempotent.
8. A stale allocation generation fails closed without decrementing a reference.
9. Lease release leaves cache content evictable; it does not itself erase the
   cached prefix.

## 4. CPU Conformance Cases

| Case | Setup | Frozen success criterion |
|---|---|---|
| T1 Physical hold | Acquire two cached blocks, then release the request refs. | Free pool is lower by exactly two blocks; both leased blocks have `ref_cnt == 1`. |
| T2 Exact release | Release the T1 lease. | Free pool increases by two; release result reports two reclaimed blocks. |
| T3 Allocation flip | Request two blocks when only one is free, then release the two-block lease and retry. | First allocation fails for capacity; retry succeeds without any other state change. |
| T4 Overlap | Two leases reference one cached block after its request ref is released. | `M({A}) == M({B}) == 0`, `M({A,B}) == 1`; final release returns one block. |
| T5 Live reference | A lease and an active request reference the same block. | Lease-only marginal reclaimability is zero. |
| T6 Stale generation | Corrupt or substitute the recorded generation before release. | Release raises a fail-closed error and changes no reference or free-pool state. |
| T7 Deadline | Advance a controlled monotonic clock beyond the bounded deadline. | Expiry releases the lease exactly once and returns the expected blocks. |
| T8 Idempotence | Release or cancel a terminal lease twice. | The second operation reports no state change and no additional free block. |
| T9 Deduplication | Acquire a lease from a block list containing duplicates. | One lease reference is added for the physical block. |
| T10 Eligibility | Attempt to lease null, unhashed, or foreign block objects. | Acquisition fails closed before mutation. |

## 5. Initial Go/No-Go Rule

The CPU hard-lease gate is `GO` only when all T1-T10 cases pass in one clean
test execution and the full pre-existing TTL retention test file also passes.

The gate is `NO-GO` when any of these conditions holds:

- a lease remains in the free queue;
- free-block delta differs from set-marginal reclaimability;
- stale generation or foreign ownership mutates state;
- repeated release decrements references again;
- an expired lease can retain capacity indefinitely;
- existing soft TTL behavior regresses.

A `NO-GO` result stops scheduler integration and GPU experiments until the
mechanism defect is corrected and a new protocol amendment is frozen. Crashes
and environment failures receive `BLOCKED` status and are not silently retried.

## 6. Scheduler-Level Gate Reserved After CPU GO

The scheduler integration must record, at minimum:

```text
event_id, schedule_tick, request_id, workflow_id,
blocking_reason, required_blocks, free_blocks, reserved_blocks,
watermark_blocks, sequence_slots_available, token_budget_available,
selected_lease_ids, marginal_reclaimable_blocks,
counterfactual_feasible, release_free_delta,
admitted_next_opportunity
```

`KV_BLOCKED` is valid only when sequence-slot, token-budget, encoder, connector,
and other applicable gates permit progress while KV capacity does not. Queue
order remains fixed during this stage.

## 7. Provenance Closure

The validation artifact must include:

- exact test command and exit code;
- stdout/stderr log;
- UTC and local timestamps;
- Python, pytest, OS, CPU, and CUDA-visibility metadata;
- Git HEAD, branch, `git status --short`, and dirty-diff digest for the vLLM
  checkout;
- SHA256 for every modified source and test file plus this protocol;
- the import-resolved path of `vllm.v1.core.block_pool`;
- a claim-evidence decision table for P0-C1 through P0-C5.

The dirty worktree is part of the material state and must remain disclosed.

## 8. Planned Command

The initial execution command is frozen as:

```bash
.venv/bin/python -m pytest \
  tests/v1/core/test_hard_kv_lease.py \
  tests/v1/core/test_ttl_prefix_cache_retention.py -q
```

No GPU process is authorized by this protocol.
