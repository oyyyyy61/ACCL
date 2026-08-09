# E1 data staging

Real SWE-Bench collection is staged as immutable runs:

```text
data/e1/swebench_real/
└── runs/
    └── <run_id>/
        ├── config/resolved.json
        ├── dataset/train.jsonl
        ├── server/
        │   ├── scheduler_events.jsonl
        │   └── scheduler_timestamps
        ├── trajectories/
        │   └── <instance_id>/
        │       └── <instance_id>.traj.json
        ├── canonical/events.jsonl
        └── logs/
```

`scheduler_timestamps` is the atomic JSON snapshot emitted on Continuum
shutdown. `scheduler_events.jsonl` is an append-only recovery journal. Each
trajectory retains `info.config.model.job_id` and every assistant message's
`extra.response.id`.

For confirmatory use, scheduler arrivals/departures are paired by request ID,
then joined to every trajectory response ID in exact order. A response with
exactly one fenced bash action creates a TTL event. A response without an
action remains in the request ledger and creates no TTL event; its original
request index is preserved so a later action cannot jump across it. Positional
fallback, unmatched requests, timing mismatches, skipped programs, and prefix
truncation fail the E1 integrity gate.

The final audit of the original canary is
`e1c_20260728_canary_qwen3_8b_single_4090_step10_reaudit_v4`. Pilot b0 v2 is an
immutable integrity failure with 10 length/no-action responses among 82 calls,
one context failure, and 63 retained reuse gaps. Those gaps are diagnostic data
and cannot be promoted.

Subsequent pilot collection uses the frozen
`qwen3_soft_nothink_obs2k_v3` data-generating process. It places `/no_think` in
the system prompt and caps both normal and timeout command output at 2,000
retained characters. This changes the model-visible observation and can change
later actions. V2 and v3 traces therefore remain separate; only v3 blocks that
pass their stage gate can enter pilot promotion.

Raw traces stay outside `results/`. E1c writes audit summaries, reports,
environment identity, and hashes to `results/e1c/<run_id>`. Only runs that pass
their stage gate can be promoted into the frozen E1 modeling input.
