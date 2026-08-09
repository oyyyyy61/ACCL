# E1g 多 Agent Feature-to-Value 开发验证

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1g_feature_value_workflow_validation_v1
- Source: `results/e1g/e1g_20260730_controlled_multi_agent_search_development_v1`
- Overall Confidence: CONTROLLED DEVELOPMENT EVIDENCE

## 验证结论

E1g 使用 135 个三 Agent workflow 完成 405 次 cache decision。全部 11 项预注册门控
通过，开发状态为 `ADVANCE_TO_WORKFLOW_HOLDOUT`。执行耗时 10.17 s，没有使用 Docker、
GPU、网络或 LLM generation。

| 数据 | 结果 |
|---|---:|
| reuse / terminal | 270 / 135 |
| terminal rate | 33.33% |
| reuse gap median / p90 / max | 9.45 / 24.29 / 37.43 ms |
| large / small 搜索耗时中位数比 | 3.45x |

`join`、`screen`、`race` 分别产生 135/0、90/45、45/90 个 reuse/terminal。small、
medium、large search 的实际工具耗时中位数为 4.21、6.10、14.52 ms，真实本地操作
保留了明确的 scope 异质性。

## 预测与策略收益

| 模型 | Horizon-averaged Brier | Mean utility | Oracle regret |
|---|---:|---:|---:|
| per-tool ECDF | 0.2092 | 47.36 ms/event | 13.35 ms/event |
| workflow hierarchical ECDF | 0.1660 | 50.54 ms/event | 10.17 ms/event |
| conditional value | 0.0600 | 54.60 ms/event | 6.11 ms/event |
| oracle | - | 60.71 ms/event | 0 |

条件模型相对 pooled Brier 降低 71.31%，相对 workflow hierarchical ECDF 降低
63.85%。条件策略相对 hierarchical utility 增加 `4.06 ms/event`，workflow bootstrap
95% CI 为 `[1.61, 6.41] ms/event`，相对 per-tool ECDF 增加 `7.24 ms/event`，oracle
regret 降低 39.90%。

五个 outer folds 的条件策略收益为 0.77、7.14、2.92、6.94、2.53 ms/event，5/5
方向为正。每个 fold 的 inner validation 都选择
`workflow_type + query_class + scope_profile + team_profile`，没有使用 test label 选择特征。

99 次完整 workflow trajectory 属性置换的平均收益为 -0.30 ms/event，q95 为
1.17 ms/event；真实收益 4.06 ms/event，upper-tail p=0.01。这与早期“属性随机打乱后
收益接近零”的观察一致，并说明本轮收益依赖可解释标签的决策时特征。

## 对主线的推进

E1g 给出训练前信息门控的正向结果：同名 `search` 内部的 workflow topology、query
和 scope 属性能够跨完整 workflow 预测 next continuation arrival，并转化为相对强
分层 ECDF 的正 utility。主问题可以继续表述为条件信息能否降低 TTL decision regret，
无需依托某一种生存模型实现。

条件策略相对 probability-only 仅增加 `0.18 ms/event`。本轮的主要增益来源是 arrival
预测；prefix benefit 和 pressure-aware value 融合的独立贡献很小。E1f 已在刻意构造
的价值冲突中观察到 39.09 ms 收益，E1g 尚未把这种冲突自然带入 workflow DGP。

因此，E1g 支持进入新 holdout，同时要求下一阶段单独门控 value integration，防止把
“更好的到达预测”扩大解释成“完整 value-aware TTL 已验证”。

## 复现检查

- 配置 SHA-256：`32466b04330fc44a9cf94117ffbd5b014fc6c1cb41347de6c7a53d6d6ff0aa91`；
- 405 条 raw events、summary、decision、environment 和日志全部通过 manifest 校验；
- 运行时源码、协议、测试、配置和 E0c corpus manifest 均通过 source manifest 校验；
- E1g 测试：6 passed；项目完整测试：157 passed、25 subtests passed；
- 五个 folds 均为 81 train、27 validation、27 test workflows。

## Fallacy Scan

- Coverage: 11/11 checked

| 类型 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | CAUTION | aggregate 收益可能掩盖 join、screen、race 的差异。 |
| Ecological fallacy | CAUTION | event utility 无法直接代表 workflow JCT。 |
| Berkson's paradox | NOTE | 完整 factorial 计划进入采集，没有按运行结果筛选。 |
| Collider bias | NOTE | reuse 与 terminal 全部进入 horizon label，没有只保留成功 continuation。 |
| Base-rate neglect | NOTE | 33.33% terminal rate和各 topology outcome 均已报告。 |
| Regression to the mean | CAUTION | 单次采集仍可能受文件缓存和系统负载影响。 |
| Survivorship bias | NOTE | terminal cache decisions 被纳入 utility，未被丢弃。 |
| Look-elsewhere effect | CAUTION | 五个有限特征集经过 inner validation 选择。 |
| Garden of forking paths | CAUTION | E1g 属开发实验，门控参考了 E1f 和 E0c 结果。 |
| Correlation != causation | NOTE | workflow/query/scope 由 factorial 设计，局部关联具有受控干预依据。 |
| Reverse causality | NOTE | 所有特征在工具执行和 continuation outcome 之前冻结。 |

## 下一门控

下一阶段建立 E1h workflow holdout，冻结后不再调整 E1g 模型：

1. 更换 corpus seed、query pattern 和 workflow composition，避免同一 factorial cell
   重复；
2. 引入真实结果驱动的分支与随机文件子集，降低 deterministic terminal 的任务捷径；
3. 预先构造并分层报告 `high-P/low-B` 与 `low-P/high-B` 竞争集合，让 probability-only
   和 value-aware policy 产生可观察分歧；
4. 将相对 probability-only 的 utility 增益和 value-conflict 子集 regret 写入主门控；
5. holdout 同时通过预测、value integration 和 shuffle gate 后，再进入物理 TTL 的
   单卡并发 JCT/throughput A/B。

这一路径把 E1g 的 arrival-information 证据与 E1f 的 physical value evidence 接到同一
确认链上。
