# E0c Main Freeze

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-07-29
- Verification Status: FROZEN
- Scientific Decision: pending

E0c main 在读取任何 E0c main duration 前冻结。E0c smoke 只验证执行链路；main 的
corpus 规模、benefit、pressure、feature availability、permutation、统计量和 gate
均已在 smoke 执行前写入 `main.json`。

| Artifact | SHA-256 |
|---|---|
| `experiments/e0c/configs/main.json` | `75ef8531457f32bd8fc683d6c3a2b5c3c5bcd0e98bf1ed75eea30984ca0e2b66` |
| `docs/e0c/PROTOCOL.md` | `0b42064b8cea7aaa975c10e709a4021d8ca371c5eba111fdfa0b5e6ef78be869` |
| `src/ml_ttl/e0c_selective_search.py` | `f0aa1a96bf5fb6293d2bc775469a7a5681fb6174259300173f887bee48ed494a` |
| `tests/test_e0c_selective_search.py` | `8b283d241e6c7f2d37808900358e7272b6eae8018de82b29b0b84e755e1cc3f1` |

允许的机械重试仅限 run ID、输出目录或修复阻止产物生成的实现错误。任何统计、
候选 TTL、corpus、DGP、特征、门槛或 estimand 变化都需要新版本协议，并使当前
main 失去预注册判定资格。

