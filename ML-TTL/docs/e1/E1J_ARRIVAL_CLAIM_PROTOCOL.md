# E1j Arrival-to-Admission Claim Canary

## Question

When a selected continuation arrives before its 20 ms TTL deadline but waits behind GPU work, can a bounded arrival claim preserve the parent continuation cache until first admission without granting protection to a late arrival?

## Design

- Three parent prefixes: 512, 2048, and 1024 tokens; Agent 1 is the selected 2048-token continuation object.
- Arms: current wall-clock expiry and bounded arrival claim.
- Scenarios: continuation submitted at 5 ms and 35 ms; TTL is 20 ms.
- Pressure: one 1024-token blocker at time zero, followed by priority-0 1024-token pollution requests at 25 ms and 30 ms. Completed pressure cache remains evictable, so the claim arm can preserve the selected object without requiring more simultaneous KV capacity.
- Admission: `max_num_seqs=1`, which keeps the Agent-1 continuation queued behind pressure.
- Capacity: 256 configured 16-token blocks; CPU offload disabled.
- Schedule: two repeats with reversed arm order, eight physical trials.

## Safety semantics

The claim is created only when the original parent protection remains active at continuation arrival. It receives a 1000 ms maximum deadline and is released immediately after `schedule()` admits the continuation. A late request cannot revive an expired protection. Strict GPU lifecycle-accounting owners fail closed because E1j has not added canonical claim events for that path.

## Gates

The current arm must never claim. The on-time claim arm must claim and release physical blocks, retain at least 256 additional cached tokens, and avoid at least 256 recomputed tokens. The late claim arm must claim zero blocks. Queue wait must exceed the original TTL, and final active protections must be zero.
