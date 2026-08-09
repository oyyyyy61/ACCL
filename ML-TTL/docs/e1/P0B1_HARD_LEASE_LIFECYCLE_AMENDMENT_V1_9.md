# P0b-1 Hard-Lease Lifecycle Amendment v1.9

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Parent Protocol: `P0B1_HARD_LEASE_LIFECYCLE_PROTOCOL.md`
- Prior Amendments: v1.1-v1.8
- Amendment Version: `p0b1_hard_lease_lifecycle_v1.9`
- Frozen At: `2026-07-31`
- Trigger: first adapter conformance execution
- Gate Result Before Freeze: `4 failed, 112 passed, 15 warnings`
- Verification Effect: adapter pass count reset to zero

## Preserved Failures and Classification

1. Probe source completion and the real scheduler witness both failed at the
   same production call: `BlockPool.sync_request_bindings()` requires the
   keyword-only `reason`. Classification: adapter implementation defect.
2. Deferred-free fixture selected two logical blocks while constructing one
   block. Classification: test-fixture contract defect.
3. Safety fixture passed integer `1` where `_cache_request_blocks` requires a
   request object. Classification: test-fixture call defect.

No failure observed a reference leak, wrong-lineage release, missing successor
hit, or pressure-mechanism contradiction. The real scheduler reached source
completion before the missing argument stopped acquisition.

## Authorized Corrections

- Pass `reason="continuum_hard_acquire"` to `sync_request_bindings`.
- Parameterize hard test metadata by `prompt_tokens` and use one full block in
  the one-block deferred fixture.
- Pass the existing request object to the safety cache helper.

After correction, rerun all v1.6 static commands and the entire frozen pytest
command. Earlier passing cases and the failed run cannot count toward the two
required repetitions.
