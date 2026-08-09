# E1n Confirmatory Reliability Protocol

## Frozen Candidate

- training scenarios：A-D；
- utility-weighted logistic；
- L2 penalty：0.001；
- harm probability threshold：0.65；
- policy：仅在 Conditional 与 per-tool 选择对象冲突且预测 harm probability >= 0.65
  时回退到 per-tool；
- capacity：128 blocks；
- TTL grid 与 utility 保持 E1l/E1m 冻结定义。

## Holdout

采集 8 个全新本地 `rg` 场景 E-L。每个场景使用独立 corpus、query、order 和 target
seeds，包含 162 workflows / 486 events。所有场景无条件进入最终分析，不依据 conflict
覆盖或结果筛除。

## Gates

- gated versus raw Conditional 总体 utility gain > 0；
- scenario-cluster bootstrap 95% CI 下界 > 0；
- 至少 7/8 scenarios 的 gain > 0；
- overall harmful recall >= 0.65；
- overall beneficial retention >= 0.80。

全部通过后才允许进入单 4090 physical A/B。任一失败均停止阈值调节，并转向概率校准或
action-regret 建模。
