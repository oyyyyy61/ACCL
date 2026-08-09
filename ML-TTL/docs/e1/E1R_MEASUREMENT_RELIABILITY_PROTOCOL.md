# E1r Measurement Reliability Protocol

E1r estimates whether arm labeling creates systematic measurement bias when gated and control arms use identical TTL actions. It keeps the six E1q diagnostic workflows and the v2 paced-pressure runtime.

## Frozen sample

- Twelve cyclic repeats per workflow.
- Three arms and six workflows, totaling 216 trials.
- Seventy-two same-action pairs.
- Four pressure requests spaced 10 ms apart; the real local tool enters the executor first.

## Frozen gates

- Per-pair token-signature agreement at least 80%.
- Absolute mean computed-token difference at most 64 tokens per pair.
- 90% bootstrap interval for mean computed-token difference contained in [-256, 256] tokens.
- 90% bootstrap interval for mean JCT difference contained in [-10, 10] ms.
- p95 load-to-tool-start delay at most 5 ms.
- All physical runtime integrity checks pass.

A pass validates the measurement path for a fresh workflow sample. It provides no policy-benefit claim.
