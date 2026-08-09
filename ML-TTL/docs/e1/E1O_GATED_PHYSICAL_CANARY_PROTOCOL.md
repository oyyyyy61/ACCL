# E1o Frozen-Gate Physical Canary Protocol

## Question

Can the E1n reliability gate drive auditable physical continuation-cache actions on
Qwen3-8B and one RTX 4090 while preserving identical tool results and workflow
branches across paired policy arms?

## Frozen arms

- `per_tool_value`: the Continuum per-tool ECDF action.
- `raw_conditional`: the ungated conditional action.
- `gated_conditional`: per-tool fallback when the frozen harm probability is at
  least 0.65, with the conditional action retained otherwise.

Every arm uses the E1j bounded arrival-to-admission claim. This holds the cache
runtime path fixed and isolates the TTL policy action.

## Canary population

The source population is the frozen E1n E-L selection-conflict set. Candidates
must have different selected-agent sets under per-tool and conditional actions.
Selection uses `sha256(selection_seed:workflow_id)` within frozen
`workflow_type × gate_action` strata. Realized harmful/beneficial labels and
utility gains do not enter selection.

Six workflows cover the five strata available in E-L. `race × fallback` receives
a second sample because it is the smallest fallback stratum. E-L has no
`screen × fallback` conflict, which limits the canary's topology coverage.

## Execution

- Qwen3-8B, bfloat16, one RTX 4090.
- 16-token blocks and 256 configured KV blocks.
- Single-sequence admission with the E1j pressure vector.
- Three paired arms, one balanced-order repeat, 18 trials total.
- Scenario-specific frozen local corpora and `rg` target construction are replayed.
- Race winners use the frozen branch to keep paired execution paths identical.

## Advancement rule

The canary advances only when all integrity checks pass: frozen sample and action
identity, reproduced tool match counts, paired branch identity, bounded TTL
registration, auditable arrival claims and releases, zero claims for unselected
objects, zero forced eviction, disabled CPU offload, and complete final cleanup.

JCT and computed-token differences are reported for diagnosis. They are not
performance gates because one repeat over six selected workflows is underpowered
and mechanism-selected.

## Next experiment

After an integrity pass, freeze a larger label-blind physical population and use
order-reversed repeats. The primary comparison is gated versus per-tool workflow
completion time. Gated versus raw conditional measures avoided harmful actions;
fallback and retain strata also serve as within-canary negative controls where two
arms intentionally share the same action.
