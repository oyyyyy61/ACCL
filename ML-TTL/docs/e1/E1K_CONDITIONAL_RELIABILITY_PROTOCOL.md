# E1k Conditional Action-Reliability Gate Protocol

## Question

当 conditional 与 per-tool value 选择不同 continuation objects 时，基于决策时预测
advantage 的冻结回退门能否减少 harmful selection conflicts，同时保留 conditional utility？

## E1k-0 Development Selection

- 数据：E1g 的 135 个 workflow、405 个 events；
- 预测：E1g 的 workflow-stratified out-of-fold pooled/conditional predictions；
- 容量：128 blocks，与后续物理 policy budget 一致；
- 阈值：`[0, .25, .5, 1, 2, 4, 8, 16, 32, 64, inf]` ms/workflow；
- 信号：conditional action 在 conditional prediction 下相对 per-tool action 的 expected
  utility advantage；
- 规则：selected-object sets 冲突且 advantage 不高于阈值时回退到 per-tool；
- 选择：最大化开发集 cross-fitted realized utility，平局选择更保守的大阈值。

E1h events、E1h outcomes 和 `workflow-0067` 不参与阈值选择。选出的单一阈值写入新配置
并计算 SHA-256 后，才执行 E1k-1。

## E1k-1 Frozen Holdout

- 数据：E1h 的 162 个 workflow、486 个 events；
- 策略：per-tool value、raw conditional、gated conditional；
- 主要比较：gated conditional 相对 per-tool value 的 mean utility gain 与 workflow
  bootstrap 95% CI；
- 安全比较：gated conditional 相对 raw conditional 的 utility、harmful-conflict recall、
  beneficial-conflict retention；
- 反例审计：`workflow-0067` 必须触发 fallback。

推进门要求 gated utility 不低于 raw conditional，相对 per-tool gain 和 95% CI 下界均为
正，harmful-conflict recall 与 beneficial-conflict retention 均达到冻结阈值。通过后才
启动 arrival-claim runtime 的物理三臂 A/B。

## Boundary

该实验评估离线 utility 和动作可靠性，不直接代表 JCT、吞吐量或生产流量。Holding cost
仍为敏感性系数，benefit 使用 E1d TTFT anchors。
