# E1 measured pilot 无效性筛查验证记录

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: validate
- Verification Status: ANALYZED
- Scientific Decision: `false`
- Protocol: `docs/e1/PILOT_FUTILITY_PROTOCOL.md`
- Primary run: `results/e1/e1_20260729_measured_pilot_futility_v2`
- Primary result: `summary/result.json`
- Development decision: `REVISE_MODEL_BEFORE_CONTINUE`

## 验证范围

- 分析输入严格限定为 promotion 批准的三个 measured v3 pilot block。
- 已采集的 main s00-s02 未进入特征、时延或效用分析，继续保持封存。
- 共 296 个事件、30 个 program、12 个 repository；其中 266 个 observed-reuse gap 进入 HABS 和 TTL utility 计算。
- 5-fold program-grouped cross-fitting、199 次 program-trajectory block shuffle 均完整执行。
- promotion 重审、事件唯一性、fold 隔离、置换标签保持和预测完整性检查全部通过。
- v1 与机械重试 v2 的 `summary/result.json` 字节一致；v2 manifest 及全部输出 SHA-256 校验通过。
- `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`：124/124 通过。

## 主要结果

| 特征族 | cross-fit HABS 改善 | shuffle q95 | 单侧 p | optimistic HABS | optimistic TTL headroom |
|---|---:|---:|---:|---:|---:|
| static | 4.447% | 7.342% | 0.800 | 8.372% | 2.726% |
| action | 7.319% | 7.676% | 0.145 | 8.838% | 2.237% |
| stage | 6.535% | 9.330% | 0.995 | 9.081% | 3.459% |
| history | 4.834% | 9.737% | 1.000 | 9.292% | 3.214% |
| combined | 4.528% | 9.332% | 0.985 | 9.588% | 3.628% |

没有特征族同时超过其 shuffle q95 并达到开发性显著性要求。`action` 是当前最接近的特征族，但 7.319% 仍低于 null q95=7.676%，单侧 p=0.145。

当前模型的实际 TTL normalized gain 在 benefit sweep 上仅为 -1.504% 至 +1.673%。即使允许在测试集上乐观选择候选，最大 TTL headroom 也只有 3.628%，低于 5% practical threshold。预测 HABS 仍有 8.372%-9.588% 的候选上限，因此数据尚未支持彻底停止 ML-TTL 路线。

## 关键诊断

1. **选择器需要重新校准。** 置换后的 outer-fold model selection rate 为 99.70%-100%。当前 1% validation-improvement 阈值几乎总会从随机特征中选出模型，普通 cross-fit CI 因选择过程而偏乐观。
2. **校准误差不满足 main gate。** per-tool ECDF baseline calibration error 为 0.000205；五个模型族为 0.01858-0.02407，远超“相对恶化不超过 10%”的正式门槛。
3. **预测改善尚未稳定转化为 TTL 收益。** 各族的实际 TTL gain 很小且会随 benefit 取值变号，说明 HABS 目标和驻留决策目标仍有错位。
4. **当前 action proxy 太粗。** `action_chars`、行数、token 数、pipe 数和 redirect 数未表达命令族、参数、目标数量、路径数量、测试范围和查询复杂度。
5. **正式置换方案存在可用性风险。** main 配置按完整 `tool sequence x outcome sequence x length` 建立 exchangeability stratum，并要求 validation 至少 20 个可置换 program。对 30-program pilot 复算仅有 3 个 program 落在重复 signature 中；继续采集前需要冻结更可行且有统计依据的置换方案。

## 无效性判定

当前结论为 `REVISE_MODEL_BEFORE_CONTINUE`：

- 证据不支持按现有配置直接继续 s03-s17。
- 证据也不足以宣告 ML 条件 TTL 路线无效。
- 建议暂停新 shard，先在 development pilot 上修订选择器、校准方法、TTL 对齐目标与 action 特征，再做一次预注册的复筛。
- s00-s02 继续封存；上述修订冻结后，E1 main 仍按独立确认集处理。

进入后续 shard 的最低恢复条件：

1. shuffle null model-selection rate 降至正式计划允许的 6% 附近；
2. 至少一个动态特征族超过其 permutation q95，且单侧 p <= 0.05；
3. calibration 满足相对 ECDF 恶化不超过 10%，或预先冻结一个有充分理由的新校准 gate；
4. optimistic TTL headroom 达到 5%，并且 cross-fit 实际 TTL gain 在主要 benefit 区间方向稳定；
5. main permutation 的 exchangeability 和最小可置换 program 数通过 pilot dry-run。

## 统计谬误扫描

| 检查项 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | NOTE | repo 贡献方向总体一致，尚未对全部 tool 子组做正式异质性检验。 |
| Ecological fallacy | PASS | 预测和效用在事件层计算，并采用 repository/program 分层 bootstrap。 |
| Berkson's bias | CAUTION | 主估计量以 observed reuse 为条件，进入分析本身可能受任务与运行状态共同影响。 |
| Collider bias | CAUTION | 对 reuse 条件化可能打开任务属性、系统压力与 continuation 到达之间的非因果关联。 |
| Base-rate neglect | NOTE | 已报告 266 reuse、28 censored、2 terminal；效应仅适用于 conditional-reuse estimand。 |
| Regression to the mean | PASS | 未按极端基线或前测值选择 program。 |
| Survivorship bias | CAUTION | HABS 与 TTL utility 排除了 terminal/cancelled/censored 事件，不能外推到全部 continuation cache 生命周期。 |
| Look-elsewhere effect | CAUTION | 检查了五个特征族和多个候选阈值；族内 shuffle 包含候选搜索，跨族 multiplicity 尚未校正。 |
| Garden of forking paths | NOTE | 筛查协议在运行比较前冻结；pilot 同时承担过采集链路开发，所有结果仅作 development evidence。 |
| Correlation vs causation | PASS | 结论保持预测性表述，不声称任务特征导致 continuation gap。 |
| Reverse causality | NOTE | 决策时特征先于目标 gap；历史 gap 仍可能携带共同系统状态，因果解释不成立。 |

