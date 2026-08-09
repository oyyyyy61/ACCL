# P0b-1 Hard-Lease Lifecycle Amendment v1.3

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendments: v1.1 and v1.2
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.3`
- Frozen At: `2026-07-31`
- Trigger: independent pre-execution scope and lineage review
- Execution State At Freeze: no P0b-1 conformance run performed

## 1. P0b-1 Mechanism Scope

P0b-1 evidence is limited to a unitary full-attention KV coordinator,
decoder-only requests, one adjacent parent-child turn edge, and no connector,
streaming, resumable request, encoder cache, hybrid KV group, or concurrent
parent edge. Deferred-free reference timing may be tested separately, but it
does not widen the supported mechanism scope.

Any broader scheduler or multi-workflow claim remains unverified until the
later harness supplies the corresponding lifecycle cases.

## 2. Exact Parent-Child Lineage

A retained parent record is eligible only when all fields agree:

```text
workflow_id == program_id
parent.program_id == child.program_id
parent.source_turn_index + 1 == child.turn_index
parent.expected_child_turn_index == child.turn_index
parent.source_request_id is non-empty
parent.lease_id is active at the arrival boundary
```

Wrong-turn, out-of-order, duplicate add, duplicate source free, and stale prior
records fail closed without renewing or releasing another handle. Lease
operations use the exact handle; owner-wide release cannot establish this gate.
Two workflows may share a physical generation, while their lineage and handle
terminal transitions remain isolated.

## 3. Event Lineage and Aggregate Semantics

Every per-block event adds:

```text
workflow_id, source_turn_index, expected_child_turn_index,
operation_id, parent_event_id, aggregate_event_id, aggregate_scope
```

`aggregate_scope` is `lease_set`. Set-marginal capacity and free-delta fields
may be repeated on child rows only when all rows share one `aggregate_event_id`.
Consumers must deduplicate that ID before summing set-level values. Per-block
rows remain the authority for `(slot, allocation_generation)` ownership.

The source request ID remains `owner_request_id`. Lifecycle-mode acquisition
requires all lineage fields; low-level P0a conformance calls may omit them and
cannot support scheduler-lineage claims.

## 4. Gate Effect

L1-L8 gain wrong-turn, stale-prior, duplicate-call, and shared-generation
isolation negatives. L12 requires complete lineage and aggregate deduplication.
L14's real production-boundary witness stays within the scope in section 1.
All prior amendments remain active.
