# P0 Hard-Lease Conformance Protocol Amendment v1.1

## Material Passport

- Parent Protocol: `P0_HARD_LEASE_CONFORMANCE_PROTOCOL.md`
- Amendment Version: `p0_hard_lease_conformance_v1.1`
- Amended At: `2026-07-31`
- Timing: after implementation review and before first execution
- Verification Status: unverified

## Rationale

Implementation review identified two ambiguity and observability risks in the
v1 mechanism contract. This amendment is prospective: no P0 command had run and
no outcome was available when it was written.

## Frozen Changes

1. Hard-lease acquisition requires every eligible block to retain a live
   request reference (`ref_cnt > 0`). The complete block list is validated before
   mutation. Acquisition therefore occurs before normal request detach/free.
   Conversion of an idle cached prefix into a hard lease is deferred from P0a.
2. Hard-lease acquisition increments runtime refs without recording a cache hit.
   This avoids contaminating access and reuse-gap metrics.
3. Release preflight checks both the selected set and the complete active
   hard-lease ownership index for each referenced allocation generation.
4. `get_num_free_blocks()` remains a pure capacity query. Deadline processing is
   driven explicitly with one decision timestamp. Scheduler integration will
   place this transition at a defined scheduling boundary.
5. Physical release and slot reallocation fail closed if the current allocation
   generation still has any hard-lease reference in the ownership index.

## Test Adjustments

- T7 acquires while the source request is live, releases the request reference,
  advances a controlled clock, confirms that a capacity query has no side
  effect, and explicitly expires the lease.
- T10 additionally rejects acquisition from an idle cached block and verifies
  that free-queue order, refcount, and active-lease state remain unchanged.

All other claims, cases, evidence limits, commands, and go/no-go conditions from
v1 remain unchanged.
