# P0b-1 Hard-Lease Lifecycle Amendment v1.2

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendment: `P0B1_HARD_LEASE_LIFECYCLE_AMENDMENT_V1_1.md`
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.2`
- Frozen At: `2026-07-31`
- Trigger: pre-execution atomicity review
- Execution State At Freeze: no P0b-1 conformance run performed

## 1. Expiry and Renewal Are Two Explicit Transitions

The scheduler invokes `expire_hard_kv_leases(decision_now)` before an arrival
renewal. The renewal API performs no implicit global expiry. This separation
prevents a renewal event-capacity failure from silently terminating unrelated
leases in the same API call.

Calling renewal while a matching lease has `deadline <= decision_now` fails
before mutation. The caller must execute the explicit expiry transition first;
the subsequent renewal then returns no matching active lease. Non-finite expiry
timestamps also fail before mutation.

## 2. One Renewal Per Parent Handle

Each hard lease may receive at most one arrival renewal. The lease records its
renewal timestamp. A duplicate arrival/renewal call returns no newly renewed
handle, emits no event, adds no reference, and leaves the deadline unchanged.
This bounds the source-to-arrival lease plus one arrival-to-admission interval
without depending on caller retry behavior.

## 3. Invalidation Preflight

Content invalidation must preflight the hard-lease ownership ledger and the
reserved terminal-event capacity before removing cache mappings or resetting
block hashes. A corrupted ownership or reservation ledger therefore fails with
the cache mapping, allocation generation, references, and events unchanged.

## 4. Gate Effect

L4 and L5 include duplicate-renewal and explicit-expiry ordering checks. L11
also covers non-finite expiry timestamps. L12 includes invalidation preflight
atomicity. All v1 and v1.1 requirements remain active.
