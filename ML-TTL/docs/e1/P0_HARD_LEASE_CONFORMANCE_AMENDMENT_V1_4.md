# P0 Hard-Lease Conformance Protocol Amendment v1.4

## Material Passport

- Parent: `p0_hard_lease_conformance_v1.3`
- Amendment Version: `p0_hard_lease_conformance_v1.4`
- Timing: after v1.3 run 1, before its planned reproduction run
- v1.3 Run-1 Observation: `56 passed, 74 warnings in 8.21s`
- Verification Status: unverified

## Review Finding

The v1.3 invalidation path released the hard reference while the block still
carried a cache hash. Existing free-queue policy therefore appended the block as
a reusable LRU candidate. The same operation then removed its hash, leaving an
unusable block at the low-priority queue tail. This violated the allocator's
existing rule that unhashed free blocks are reclaimed first.

## Frozen Correction

1. Remove the invalidated cache hash before releasing the hard reference, so
   `free_blocks()` classifies the final content state correctly.
2. When no mapping remains, still close any residual hard lease before return.
3. Extend the invalidation case to require the newly unhashed block at the head
   of the free queue.

The v1.3 run-1 result remains preserved. Two successful v1.4 runs are required
for P0a GO.
