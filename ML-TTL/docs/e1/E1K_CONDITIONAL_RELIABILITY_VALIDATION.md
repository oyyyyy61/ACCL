# E1k Conditional Action-Reliability Validation

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1k_conditional_reliability_validation_v1
- Sources: `results/e1k/e1k_20260730_development_reliability_select_v1` and
  `results/e1k/e1k_20260730_frozen_conditional_reliability_holdout_v1`
- Overall Confidence: FROZEN NEGATIVE GATE EVIDENCE

## 验证结论

E1k 检验了一个保守回退规则：conditional 与 per-tool 选择不同 continuation objects，
且 conditional 模型自评 advantage 不高于冻结阈值时，回退到 per-tool value。

E1k-0 使用 E1g 的 135 个 workflow 和 out-of-fold predictions，冻结阈值为
`1.0 ms/workflow`。E1k-1 随后首次读取 162 个 E1h holdout workflow。该 gate 在 holdout
上没有触发任何回退，未捕获 `workflow-0067`，状态为
`HOLD_OR_REDESIGN_CONDITIONAL_GATE`。当前不能启动 conditional 物理三臂 A/B。

## E1k-0 Development

- 135/135 workflows、405/405 events；
- 70 个 selected-object conflicts；
- 64 个 beneficial conflicts、0 个 harmful conflicts、6 个 equal conflicts；
- 1.0 ms 阈值回退 4 个 equal conflicts；
- gated 与 raw conditional utility 相同，均为 37.87 ms/event；
- per-tool value 为 25.45 ms/event。

开发集缺少 harmful selection conflict，因此能够选择“无损的低 advantage 回退”，无法
证明该信号能够识别自信错误。阈值、规则和 holdout 门在读取 E1h 前均已固化。

## E1k-1 Holdout

| 策略 | Mean utility | Oracle regret |
|---|---:|---:|
| Per-tool value | 34.17 ms/event | 9.81 ms/event |
| Raw conditional | 34.79 ms/event | 9.19 ms/event |
| Gated conditional | 34.79 ms/event | 9.19 ms/event |

Gated conditional 与 raw conditional 完全相同，162 个 workflow 中 fallback 为 0。
相对 per-tool value：

- mean utility gain 为 `0.616 ms/event`；
- workflow bootstrap 95% CI 为 `[-1.864, 2.932] ms/event`；
- 50 个 workflow 为正，65 个相同，47 个为负。

52 个 selection conflicts 中包含 15 个 harmful、30 个 beneficial 和 7 个 equal。
Harmful-conflict recall 为 0%，beneficial-conflict retention 为 100%。8 项门控中 3 项失败：

- `known_action_error_falls_back=false`；
- `harmful_conflict_recall=false`；
- `gated_ci_vs_per_tool_lower_positive=false`。

## workflow-0067

该 race/aligned workflow 的 frozen actions 为：

- per-tool：`[0, 20, 0]`，选择实际 continuation 的 Agent 1；
- conditional：`[0, 0, 20]`，选择 terminal Agent 2；
- conditional realized utility：`-12.25 ms/workflow`；
- per-tool realized utility：`160.85 ms/workflow`。

Conditional 模型仍给错误动作 `32.93 ms/workflow` 的预测 advantage，因此 1.0 ms gate
不会回退。该结果揭示信号结构上的弱点：同一个 conditional 模型同时产生动作和评估
该动作的 advantage，模型发生排序错误时仍可能给出较高自信。

## Exploratory Diagnosis

以下分析发生在冻结判定之后，只用于设计新开发实验：

| 子集 | Advantage median | Runner-up margin median |
|---|---:|---:|
| 15 harmful conflicts | 32.93 ms | 0.016 ms |
| 30 beneficial conflicts | 68.12 ms | 1.242 ms |

Harmful margin 范围为 `[0, 1.358] ms`，beneficial margin 范围为
`[0.272, 2.718] ms`。Runner-up margin 显示潜在信息价值，但区间重叠，且这些数值来自
已经消费的 E1h holdout，不能用于选择下一阈值。

Harmful conflicts 主要位于 join/uniform 和 race/aligned：join 有 8 个 harmful、race 有
7 个 harmful，screen 为 0。该分布说明新的开发集需要覆盖 quorum、winner-take-all 和
近似同价值对象之间的排序错误。

## 完整性

- E1k-0 只读取 E1g，E1k-1 配置在读取 E1h 前固定阈值与门控；
- E1k-1 的 162/162 workflow 和 486/486 event 完整；
- raw workflow decisions 离线重算六个结果区段，与保存结果逐字段一致；
- 两份配置 SHA-256、7 项 result manifest 和 12 项 source manifest 全部通过；
- 项目测试 179/179 通过。

E1k-0 配置 SHA-256：`dc3a04fea8dc6c4804e859dd13805d8b2772ec2e9e1f4298fffca713ac9c2c7c`。

E1k-1 配置 SHA-256：`148fd32df4d099ce30148190c1ec0b8094f212e853a35171155e7dc5589a2f71`。

## Fallacy Scan

11/11 checked。

| 类型 | 结论 | 说明 |
|---|---|---|
| Simpson's paradox | CAUTION | Harmful conflicts 集中在 join/uniform 和 race/aligned，总体均值会掩盖异质性。 |
| Ecological fallacy | 未见 | 分析和推断单位均为 workflow action；不外推为生产 JCT。 |
| Berkson's paradox | 未见 | 162 个计划 holdout workflow 全部进入分析。 |
| Collider bias | 未见 | 没有按 continuation 成功筛选，terminal 与错误动作均被保留。 |
| Base-rate neglect | CAUTION | 开发集 harmful base rate 为 0，暴露了覆盖不足。 |
| Regression to mean | 未见 | 没有按极端 utility 选择 holdout workflow。 |
| Survivorship bias | 未见 | 没有丢弃失败或 terminal workflow。 |
| Look-elsewhere effect | 未见 | 冻结 gate 使用预注册阈值和比较；margin 分析标记为探索性。 |
| Garden of forking paths | CONTROLLED | 不在 E1h 上重调阈值；失败结果原样保留。 |
| Correlation and causation | CAUTION | 离线 utility 支持动作比较，尚未形成物理 JCT 因果证据。 |
| Reverse causality | 未见 | 决策信号在 realized outcome 之前计算。 |

## 下一门控

暂停 conditional 物理三臂 A/B。下一步创建新的 E1l reliability development stress set：

1. 使用真实本地工具自然产生 race winner、join quorum 和 terminal/reuse 结果；
2. 分层保证 development 中存在足够 harmful 和 beneficial selection conflicts；
3. 候选信号包括 action runner-up margin、叶节点支持度、跨折/ensemble disagreement、
   conditional-per-tool selected-object conflict；
4. 使用 nested out-of-fold 方式选择 gate，禁止 outcome feature 进入决策时输入；
5. 冻结 gate 后创建新的 corpus/query seed 和 workflow holdout；
6. 新 holdout 同时通过 harmful recall、beneficial retention、utility CI 后，再进入
   arrival-claim runtime 的物理三臂 A/B。

E1h 已承担 E1k-1 的确认性评估，后续只能作为诊断集和已知反例集。
