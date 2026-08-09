# P0b-1 Hard-Lease Lifecycle Amendment v1.10

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendments: v1.1-v1.9
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.10`
- Frozen At: `2026-07-31`
- Trigger: independent evidence and post-pass code audits
- Prior Observation: `116 passed` twice under v1.9
- Gate Result At Freeze: `HOLD_P0B1_CORRECTNESS`
- Verification Effect: all P0b-1 passing repetitions reset to zero

## 1. Preserved Audit Failures

The v1.9 adapter performed retention-cap preflight, scope checks, and hard
acquisition before entering the protected base-free call. An exception could
therefore skip `Scheduler._free_request()`. Production `finish_requests()` had
already removed the batch from queues, so one policy exception could retain the
current request's KV references and leave later batch members out of queue but
unfinished. This directly satisfies the v1.6 `source-reference leak` HOLD rule.

The audit also found that a lease-only physical reference could satisfy the
low-level acquisition eligibility test. P0 amendment v1.6 governs that defect.

The two v1.9 green repetitions remain valid for their exercised happy paths and
regressions. They cannot support a lifecycle GO decision.

## 2. Frozen Production Failure Semantics

1. Static hard-mode metadata and scope are validated at `add_request()` before
   parent renewal, adapter state insertion, or base scheduler enqueue.
2. A dynamic source-retention failure, including retention-map capacity, event
   capacity, missing live ownership, or soft/hard overlap, creates no new active
   lease and cannot interrupt the base scheduler's finish loop.
3. Every non-duplicate finished request invokes base detach exactly once.
   Adapter-side preparation failures are recorded in a bounded counter and one
   sticky first-failure record, then base detach completes without rethrowing
   the policy exception.
4. The sticky record marks the scientific run invalid. A conformance negative
   may pass operational cleanup while the corresponding experiment run remains
   `HOLD`; silent fallback cannot contribute treatment evidence.
5. If base detach itself fails after a lease was acquired, the exact new lease
   is closed and the base exception propagates. Adapter policy errors never mask
   a base cleanup error.
6. Soft-TTL overlap is checked before hard acquisition. The v1.10 hard-only arm
   treats any selected-generation overlap as an invalid experimental state.

## 3. Event Lineage Clarification

This amendment prospectively narrows v1.3's phrase "all lineage fields" to
schema presence plus non-empty values where a parent exists. An `acquired` hard
lease event is the root of its hard-lease event graph and has
`parent_event_id = null`. Every `renewed` and `terminal` child points to the
acquisition `operation_id`. The real scheduler witness must assert both rules.

This establishes exact lineage within the hard-lease stream. It does not claim
a referential join to an external request-finished event stream.

## 4. Event Consumer and Pointer Ownership

The scheduler-level drain returns one bounded batch containing the canonical
event order and an exact grouping by `lease_id`. The experiment runner owns
persistence after drain and must periodically consume batches during pressure
runs; request callbacks cannot drain the global buffer. Set-level fields are
deduplicated by `aggregate_event_id` within the exact lease group.

Admission, cancellation, reset, shutdown, and successful terminal replay clear
actionable lease-handle pointers from adapter request state. A terminal handle
may appear only in an immutable drained event or bounded BlockPool tombstone.

## 5. Mandatory v1.10 Cases

- A real scheduler retention-cap failure finishes and frees a source request,
  issues no lease, and latches scientific invalidity.
- A real scheduler event-capacity failure has the same cleanup properties.
- A two-request production finish batch cleans both requests when the first and
  second hard-retention attempts fail.
- Static scope failure is rejected before enqueue with no renewal or adapter
  state mutation.
- Lease-only bootstrap fails atomically under P0 v1.6.
- Soft overlap fails before hard-reference or hard-event mutation.
- Successful admission clears the child state's actionable parent handle.
- The scheduler drain preserves canonical order and exposes exact lease groups.
- Real acquired events are roots; all renewal and terminal events point to the
  acquisition operation.
- All v1.1-v1.9 positive, lifecycle, deferred-free, reset/shutdown, soft-TTL,
  GPU-accounting, and P0 allocator regressions remain green.

## 6. Go/No-Go

P0b-1 receives `GO_WITHIN_V1_3_SCOPE` only after static checks and the complete
frozen CPU suite pass twice in separate processes under identical source hashes.
The positive real witness must have no sticky policy failure. Negative failure
cases must clean all request refs while retaining their expected invalid marker.

Any request/KV leak, finish-batch corruption, lease-only bootstrap, acquisition
after soft overlap, actionable terminal pointer, event reordering/loss, false
lineage parent, or unlatched policy fallback yields `HOLD_P0B1`. P0b-2, GPU, and
multi-workflow performance execution remain paused until this gate passes.

