# E1h 冻结 Workflow Holdout 验证

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: ANALYZED
- Version Label: e1h_workflow_holdout_validation_v1
- Source: `results/e1h/e1h_20260730_frozen_local_search_holdout_v1`
- Overall Confidence: CONFIRMATORY LOCAL WORKFLOW EVIDENCE

## 验证结论

E1h 使用 E1g 的 405 条冻结训练事件，在新 corpus、query pattern、随机文件子集和
结果驱动分支上采集 162 个三 Agent workflow、486 个 cache decisions。13 项预注册
门控全部通过，状态为 `ADVANCE_TO_PHYSICAL_TTL_AB`。运行耗时 27.08 s，没有使用
GPU、Docker、网络或 LLM generation。

| 数据 | 结果 |
|---|---:|
| reuse / terminal | 283 / 203 |
| terminal rate | 41.77% |
| reuse gap median / p90 / max | 6.10 / 11.94 / 16.78 ms |
| large / small 搜索耗时中位数比 | 2.03x |

common、sparse、absent 的 reuse rate 分别为 88.27%、59.88%、26.54%。join、screen、
race 分别为 79.63%、61.73%、33.33%。真实文件抽样和分支结果保留了同名 search 内部
的可预测异质性。

## 预测泛化

| 模型 | Horizon-averaged Brier | Calibration error |
|---|---:|---:|
| per-tool ECDF | 0.2346 | 0.0734 |
| workflow hierarchical ECDF | 0.2116 | 0.0734 |
| frozen conditional | 0.1635 | 0.0748 |

冻结 conditional 模型相对 per-tool Brier 降低 30.30%，相对 workflow hierarchical
降低 22.71%。校准误差相对 hierarchical 增加 0.0014，满足 0.05 guardrail。绝对
calibration error 为 0.0748，说明分布迁移下仍需校准或 fallback，Brier 收益主要来自
区分能力。

## 容量约束收益

| 策略 | Utility | Oracle regret | 平均驻留 blocks |
|---|---:|---:|---:|
| probability-only | 27.07 ms/event | 16.90 ms/event | 103.90 |
| workflow hierarchical value | 31.72 ms/event | 12.26 ms/event | 128.00 |
| per-tool ECDF value | 34.17 ms/event | 9.81 ms/event | 128.00 |
| frozen conditional value | 34.79 ms/event | 9.19 ms/event | 120.89 |
| oracle | 43.98 ms/event | 0 | 99.56 |

conditional-value 相对 probability-only 总体增加 `7.71 ms/event`，完整 workflow
bootstrap 95% CI 为 `[5.45, 10.23]`，oracle regret 降低 45.62%。预指定 crossed 子集
增加 `8.10 ms/event`，95% CI 为 `[4.13, 12.39]`，regret 降低 45.86%，驻留选择
分歧率为 51.85%。这给出 value integration 的独立正证据。

conditional-value 相对 hierarchical 增加 3.06 ms/event，95% CI `[0.36, 5.67]`。
99 次冻结模型 workflow-trajectory feature shuffle 的平均收益为 -4.27 ms/event，q95
为 -2.25，真实收益为 3.06，upper-tail p=0.01，说明预测收益依赖决策时属性。

## 强基线诊断

预注册门控没有要求 conditional-value 战胜已知对象价值的 per-tool ECDF。事后完整
workflow bootstrap 显示两者差值为 `+0.616 ms/event`，95% CI
`[-1.888, 2.869]`；50 个 workflow 为正、65 个相同、47 个为负。当前数据支持价值感知
容量管理，也支持 conditional arrival prediction 相对 workflow-only 分层模型；它对
`per-tool ECDF + object value` 的额外 utility 提升仍缺少确定证据。

收益存在明确场景差异。conditional-value 相对 probability-only 在 join、screen、race
上分别为 9.67、13.35、0.11 ms/event，在 aligned、crossed、uniform value profile 上
分别为 14.83、8.10、0.21 ms/event。总体方向没有发生 Simpson reversal，平均收益集中
在有价值差异且 workflow 不完全受 winner-take-all 限制的场景。

## 复现与完整性

- 配置 SHA-256：`54c2007fedb5b84fa4c495d17f4e72ace4b749dff3e95d36dff331deac3e8d31`；
- corpus manifest SHA-256：`d881d31d94a1ca14d92eadb029170fd7bed4345651371e4cbeec4ca1c17333ed`；
- 486 条 raw events、summary、environment、日志和 source manifest 均通过哈希校验；
- 从 raw events 离线重算的 dataset、duration、integrity、prediction、utility、comparison、
  shuffle 和 decision 八个区段与保存结果完全一致；
- E1h 单元测试 5/5 通过，项目完整 `unittest` 162/162 通过；
- 本报告没有重新采集环境敏感的 `rg` 时序，因此验证状态保持 `ANALYZED`。

## Fallacy Scan

- Coverage: 11/11 checked

| 类型 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | CAUTION | 分层方向未反转，race 和 uniform 的收益接近零，aggregate 会掩盖异质性。 |
| Ecological fallacy | CAUTION | ms/event utility 无法直接外推为 workflow JCT、吞吐量或线上用户收益。 |
| Berkson's paradox | NOTE | 162 个计划 workflow 全部进入分析，没有按结果筛选。 |
| Collider bias | NOTE | terminal、race loser 和 quorum failure 全部保留，没有按 continuation 成功筛选。 |
| Base-rate neglect | NOTE | 总体及 topology/query 的 reuse/terminal rate 均已报告。 |
| Regression to the mean | CAUTION | 单次本地时序采集仍可能受 page cache 和主机负载影响。 |
| Survivorship bias | NOTE | 203 个 terminal events 全部进入 Brier 和 utility。 |
| Look-elsewhere effect | NOTE | 13 项门控和两个主 comparison 在执行前冻结，事后 per-tool CI 已显式标记。 |
| Garden of forking paths | NOTE | 配置、模型、语料 seed 和门控均在 holdout 前冻结，运行后没有调参或重试。 |
| Correlation != causation | CAUTION | value profile 和容量为受控构造，结论限于该 DGP，尚未证明线上系统因果收益。 |
| Reverse causality | NOTE | 所有特征、benefit 和容量在工具结果及 continuation outcome 之前固定。 |

## 下一门控

下一阶段进入单卡 Qwen3-8B 物理 TTL 并发 A/B，并将强基线差异设为主判据：

1. 同一冻结多 Agent workflow trace 对比 immediate eviction/LRU、Continuum per-tool
   ECDF、per-tool ECDF + object value、frozen conditional-value；
2. 使用 current-vLLM 的物理 TTL pin 和 block telemetry，施加可重复的 KV 压力波次；
3. 主指标为 workflow completion time 和 throughput，次指标为 TTFT、KV hit、recompute、
   protected blocks、forced eviction 和 CPU offload bytes；
4. 首要配对检验比较 conditional-value 与 `per-tool ECDF + object value`，同时报告
   conditional-value 与原始 Continuum per-tool ECDF；
5. 若只观察到 value-aware 基线收益，论文贡献收敛到 capacity-aware continuation
   residency；若 conditional 策略继续取得稳定 JCT/throughput 增益，再保留 ML-TTL 主线。

E1h 允许启动物理验证，尚不构成端到端系统收益结论。
