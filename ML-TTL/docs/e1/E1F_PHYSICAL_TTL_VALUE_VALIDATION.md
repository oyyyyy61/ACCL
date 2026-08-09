# E1f Agent Continuation Cache 物理 TTL 价值选择验证

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1f_physical_ttl_value_validation_v1
- Source: `results/e1f/e1f_20260730_qwen3_8b_single_4090_physical_ttl_smoke_v1`
- Overall Confidence: CONTROLLED MECHANISM EVIDENCE

## 验证结论

冻结的 E1f smoke 在一张 RTX 4090、本地 Qwen3-8B 和 255 个可竞争 KV blocks 上完成。
24 个独立 trial 的 14 项预注册门控全部通过，且两次顺序反转均保持相同方向。

| 场景 | LRU 期望 TTFT | Protect-high | Protect-low | High 相对 LRU 收益 |
|---|---:|---:|---:|---:|
| probability_signal | 93.42 ms | 41.67 ms | 94.05 ms | 51.76 ms |
| benefit_probability_conflict | 87.76 ms | 48.67 ms | 87.99 ms | 39.09 ms |

概率场景的两个 repeat 收益为 50.16、53.35 ms；概率与 benefit 排序冲突场景为
38.99、39.18 ms。protect-low 在冲突场景相对 LRU 为 -0.24 ms，说明只选择复用概率
较高的 512-token 对象没有得到净收益；将概率与重算收益联合后应选择复用概率较低、
重算代价更高的 2048-token 对象。

## 物理机制证据

| 场景 | Protect-high 注册 blocks | 压力跳过 protected candidates | Forced | Expired | High cached |
|---|---:|---:|---:|---:|---:|
| probability_signal | 64 | 128 | 0 | 0 | 1024/1024 |
| benefit_probability_conflict | 128 | 384 | 0 | 0 | 2048/2048 |

selected continuation 在 8/8 对应 trial 中均报告
`continuum_continuation_was_pinned=true` 和 `continuum_prior_kv_outcome=reused`。
无保护 LRU 的 high 均为 0 cached tokens，low 分别保留 1008/1024 和 512/512 tokens。
最终 snapshot 中 active protections 为 0，表明每轮 reset 和终止清理没有残留 lease。

运行日志中的 `no KVConnector found` warning 对应未启用的 CPU transfer 子系统。本轮
使用 `kv_policy_scope=ttl_only`；`registered_blocks`、`skipped_evict_blocks`、命中结果和
reuse telemetry 共同确认 block-pool TTL 路径已执行。

## 对研究主线的含义

E1f 给主线增加了两项正向证据：

1. TTL 决策能够在真实 GPU KV 容量竞争中改变 continuation residency；
2. cache 对象的 next-arrival 概率与 prefix 重算收益存在异质性时，联合价值排序能够
   获得高于 LRU 和单信号策略的局部期望延迟收益。

当前证据尚未回答特征能否从真实 agent workflow 中稳定预测这些量，也没有证明更复杂
的 ML 优于 per-tool ECDF。论文主问题应继续围绕“条件信息能否降低决策 regret 并转化
为系统收益”，物理 TTL 作为动作实现与机制证据，避免将贡献限定到某个具体生存模型。

## 复现检查

- 配置 SHA-256：`f99c2918fa7ff183a3f9fb6e8d88a4d94f1dc3421e7ef2ad123b7f4be46f1ff7`；
- 结果 bundle 的 7 个内容文件均通过 manifest 校验；
- 运行时源码、测试、协议和配置均通过 source manifest 校验；
- 项目测试：151 passed、25 subtests passed；
- current-vLLM adapter：5 passed；物理 TTL block-pool：20 passed；
- 运行时：vLLM `0.1.dev18192+g173016d22`、Torch `2.11.0+cu130`、RTX 4090。

## 统计与限制

每个 cell 只有两个重复，当前结果适合机制 smoke，无法提供稳定置信区间。概率为合成
反事实权重，并假设 high/low 中恰有一个 continuation 到达。压力、对象长度和收益锚点
均使用开发结果设计，后续确认性实验需要新 workflow、冻结 holdout 和更多 engine
lifecycle。单并发 TTFT 不可直接外推到吞吐量或端到端 workflow completion time。

## Fallacy Scan

- Coverage: 11/11 checked

| 类型 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | CAUTION | 两个受控场景不能覆盖全部长度与压力交互。 |
| Ecological fallacy | CAUTION | 对象级 TTFT 收益不等于 workflow JCT。 |
| Berkson's paradox | NOTE | 场景由冻结容量算术构造，没有按结果筛选。 |
| Collider bias | NOTE | 没有按任务成功或实际复用结果事后条件化。 |
| Base-rate neglect | CAUTION | 到达概率来自设计权重，尚未由线上 trace 估计。 |
| Regression to the mean | CAUTION | 两次重复不足以排除跨 engine lifecycle 波动。 |
| Survivorship bias | CAUTION | terminal、cancel、timeout continuation 未覆盖。 |
| Look-elsewhere effect | NOTE | 两场景、策略和门槛在运行前冻结。 |
| Garden of forking paths | CAUTION | 场景使用 E1d/E1e 开发结果构造。 |
| Correlation != causation | NOTE | TTL protection 为受控干预，局部 residency effect 可作因果解释。 |
| Reverse causality | NOTE | 保护决策在 pressure 和 probe 到达前写入。 |

## 下一门控

下一阶段暂停扩大 GPU 场景，先建立 E1g feature-to-value 开发回放：

1. 创建小型多 agent 本地工作流，任务类型、查询范围、程序阶段、prefix tokens 和 GPU
   pressure 在 TTL 决策时可观测；
2. 标签使用 next continuation arrival/censoring，benefit 使用 E1d 曲线或在线校准值；
3. 比较 per-tool ECDF、rolling/hierarchical ECDF、probability-only、benefit-only、
   简单可解释 value model 和 oracle；
4. 报告 grouped cross-fitting 的 Brier/calibration、utility、oracle regret，并加入属性
   shuffle 与 unseen workflow/repo 对照；
5. 只有条件特征稳定降低 oracle regret，才把最佳策略带回物理 TTL 并发 JCT A/B。

这一门控直接检验 ML 所需的信息增益，同时保留 E1f 已证明的系统动作收益空间。
