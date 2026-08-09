# E1p Confirmatory Physical A/B Protocol

E1p tests whether the frozen E1n reliability gate reduces Qwen3-8B workflow
completion time relative to the Continuum per-tool ECDF policy under controlled
single-RTX-4090 KV pressure.

The population contains four label-blind hash-selected workflows from each of the
five topology/gate strata available in E-L. All six E1o canary workflows are
excluded. The source data has no `screen × fallback` conflict, so that cell remains
outside the claim.

Each workflow runs `per_tool_value`, `raw_conditional`, and `gated_conditional`
with two order-reversed repeats. All arms use the E1j arrival-to-admission claim,
the same local `rg` tools, frozen branch identity, 256 configured KV blocks, and
the same pressure vector. The schedule contains 120 trials.

The primary endpoint is paired gated-versus-per-tool workflow completion time.
Uncertainty uses a workflow-cluster 90% bootstrap interval. Computed continuation
tokens must be noninferior and p95 JCT cannot exceed 1.05 times per-tool. Gated
versus raw conditional and per-stratum effects are secondary diagnostics.

A primary pass requires every integrity check, positive mean JCT gain, a positive
bootstrap lower bound, token noninferiority, and the p95 guardrail. Weaker outcomes
are classified separately so recomputation savings and unresolved JCT evidence do
not get reported as a latency win.
