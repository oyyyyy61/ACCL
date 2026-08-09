# P0 Hard-Lease Conformance Protocol Amendment v1.3

## Material Passport

- Parent: `p0_hard_lease_conformance_v1.2`
- Amendment Version: `p0_hard_lease_conformance_v1.3`
- Timing: after v1.2 execution, before P0a GO decision
- v1.2 Observation: `54 passed, 72 warnings in 8.02s`
- Verification Status: unverified

## Review Finding

Independent review found a deterministic acquisition atomicity gap. The code
validated a computed deadline after incrementing block references. Two finite
inputs whose sum overflowed could therefore raise without creating a releasable
lease ledger entry. Review also found that explicit cache invalidation could
remove the content mapping of a hard-leased block while leaving its capacity
reference active.

## Frozen Corrections

1. Compute and validate the bounded deadline before any reference, generation,
   lease, statistic, or free-queue mutation.
2. Add a conservation test using finite values that overflow the computed
   deadline and compare the complete state digest before and after rejection.
3. Content invalidation first terminates every hard lease touching the current
   allocation generation, then removes the mapping.
4. Add an invalidation test that verifies lease closure, exact free delta, and
   terminal replay idempotence.

The v1.2 pass remains evidence for its covered inputs. The same amended command
must pass twice after these corrections before P0a can receive `GO`.
