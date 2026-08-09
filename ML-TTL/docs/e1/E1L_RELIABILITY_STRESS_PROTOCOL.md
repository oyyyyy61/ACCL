# E1l Reliability Stress Development Protocol

## Question

新的真实本地工具开发集能否覆盖足够的 harmful 与 beneficial selection conflicts，从而
训练独立的 action-reliability model？

## E1l-0 Collection

- 162 个三 Agent workflows；
- topology：join、screen、race；
- value profile：aligned、crossed、uniform；
- 新 corpus/query/order/target seeds，与 E1h 隔离；
- continuation outcome、join quorum 和 race winner 由真实本地 `rg` 结果产生；
- Conditional 与 per-tool 使用相同 E1g frozen prediction model 和 128-block budget。

## Coverage Gates

- selection conflicts 至少 35；
- harmful conflicts 至少 10；
- beneficial conflicts 至少 18；
- harmful 与 beneficial 各覆盖至少两个 topology，每个被计入 topology 至少 3 个样本。

覆盖门通过后进入 E1l-1 nested out-of-fold reliability model。E1h 不参与数据采集、模型
训练或阈值选择。

## E1l-1 Action Reliability

- 训练对象限定为 Conditional 与 per-tool 选择缓存对象不同的 workflow；
- 预测目标为回退到 per-tool 的实现效用增量；
- 输入仅使用决策时可见的 workflow、value、team pressure、动作差异、Conditional
  advantage 与 runner-up margin；
- 使用带类别平衡和 L2 正则的逻辑模型；
- 同一 `workflow_type × value_profile × team_profile` cell 的 repetitions 整组进入
  同一 fold；
- 外层 OOF 估计门控收益，内层 OOF 选择正则强度和 fallback threshold。

E1l-1 需同时满足：每事件 OOF 效用增量为正、workflow bootstrap 95% CI 下界为正、
harmful conflict recall 至少 0.65、beneficial conflict retention 至少 0.80。通过后仅允许
冻结模型并创建新 seed holdout。

v3 将 conflict 的训练权重设为 `|per-tool utility - Conditional utility|`，并加入所选
Agent 的训练 cell 支持度、Conditional 与 pooled 概率分歧、概率隐含效用方差。该设计
针对 v2 中同特征冲突数量相等、错误代价明显不对称的情况。

## Boundary

E1l-0 只验证可靠性标签覆盖。该阶段不产生 GPU JCT、throughput 或 physical KV 结论。
