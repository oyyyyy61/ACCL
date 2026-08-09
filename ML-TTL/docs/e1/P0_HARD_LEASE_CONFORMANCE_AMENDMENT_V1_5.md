# P0 Hard-Lease Conformance Protocol Amendment v1.5

## Material Passport

- Parent: `p0_hard_lease_conformance_v1.4`
- Amendment Version: `p0_hard_lease_conformance_v1.5`
- Timing: after v1.4 run 1, before final reproduction
- v1.4 Run-1 Observation: `56 passed, 74 warnings in 8.08s`
- Verification Status: unverified

## Frozen Correction

Release preflight now rejects any active hard-leased block that retains free-list
links. This closes the last identified path where corrupted queue membership
could let the commit phase change references before detecting a free-delta
mismatch. A deterministic corruption case must demonstrate zero mutation before
P0a GO.

Hard-lease canonical lifecycle events remain a declared P0b requirement. P0a
continues to use direct runtime state and has an allocator-conformance evidence
ceiling.
