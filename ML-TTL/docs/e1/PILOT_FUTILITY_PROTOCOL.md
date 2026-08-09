# E1 measured pilot 无效性筛查协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan -> run -> validate
- Origin Date: 2026-07-29
- Verification Status: PREREGISTERED_BEFORE_PILOT_LATENCY_ANALYSIS
- Config: `../../experiments/e1/configs/pilot_futility_v1.json`

`v1` 在全部统计计算完成后的 Markdown 报告渲染阶段因 canonical summary 字段名
错误而中止。`pilot_futility_v2.json` 是机械 retry：只增加 `retry_of` 并把 `run_id`
改为 `e1_20260729_measured_pilot_futility_v2`；输入、特征、fold、seed、模型、指标和
决策规则保持逐字段一致。v1 部分输出目录保留，不进入科学解释。

## 1. 目的与结论边界

本筛查在继续采集 E1 confirmatory main 前，使用已经完成的三个 v3 pilot block
判断当前数据、特征和模型是否仍有跨越正式门槛的合理可能性。筛查只产生开发性
决策，`scientific_decision=false`，不能形成 ML 有效、TTL 收益或 JCT 改善结论。

main `s00`、`s01` 和 `s02` 不进入输入，也不读取其 latency-feature 关联。筛查代码
只能从 pilot promotion 文件解析输入路径；配置中不接受任意 raw main 路径。

## 2. 冻结输入

promotion 文件必须满足：

- SHA-256 为 `4d73217133be0ff84f733ba65bebf09f54bcdfb018101ed45f1c5dbcc780431e`；
- decision 为 `MAIN_180`，hard gate 通过；
- 精确包含 3 个 v3 pilot block；
- 聚合得到 30 programs、12 repos、296 events 和 266 observed reuse gaps；
- 每个 bundle manifest、status、canonical trace 和 request-ID join 重新通过现有
  `e1c_promotion` fail-closed audit。

v2 pilot、smoke、canary、repair canary、失败运行与全部 main shard 均排除。

## 3. 估计目标

主估计目标保持为：

```text
reuse_gap_distribution_conditional_on_observed_reuse
```

terminal、cancelled 和 censored 事件保留用于数据审计，但不进入当前 HABS 与 TTL
utility。该条件化会高估普遍驻留价值，报告必须保留这一限制。

## 4. 特征族

每个特征族单独选择一棵 depth-one hierarchical empirical survival tree：

1. `static`: `problem_chars`, `problem_lines`, `problem_code_fences`；
2. `action`: `action_chars`, `action_lines`, `action_tokens`,
   `action_pipe_count`, `action_redirect_count`；
3. `stage`: `turn_index`, `context_chars`, `previous_observation_chars`；
4. `history`: `prior_gap_count`, `prior_gap_last_ms`, `prior_gap_mean_ms`；
5. `combined`: 上述全部字段。

所有方法始终观察 `tool_name`，由 paper ECDF 的 per-tool/global/fixed fallback 处理。
当前 trace 没有结构化命令参数；action 特征只能作为复杂度代理。负结果不能排除路径
数量、查询模式和测试目标数等尚未采集的结构化参数。

## 5. Cross-fitting

- 以 program 为不可拆分分组，使用固定 seed 的 5-fold repo-aware balanced split；
- 每轮一个 outer test fold、下一个 fold 作为 inner validation，其余三个 folds 训练；
- 候选阈值和模型选择不能读取 outer test 标签；
- 选中 split 后在 inner train+validation 上 refit，再预测 outer test；
- 每个 program 恰好进入一次 outer test；
- 使用 repo->program hierarchical bootstrap 报告配对 HABS 区间。

pilot 规模无法满足 main 的 branch program 门槛，因此筛查使用冻结的 pilot-only
门槛：每个 branch 至少 20 events、3 programs 和 2 repos。该调整只用于判断信号
可行性。

## 6. 负对照

原 main 的 exact `tool sequence x outcome sequence x length` 置换在 pilot 中只有
3/30 programs 可交换，无法用于本筛查。筛查冻结为：

```text
program_trajectory_within_length_outcome
```

在相同 event count 与 outcome sequence 的 program strata 内，用无固定点的完整轨迹
置换移动被测特征，保持目标 program 的 event ID、tool、outcome、duration 和顺序。
当前 pilot 有 28/30 programs 可交换。运行 199 次，记录 HABS 零分布、模型选择率、
经验上尾 p 值和标签哈希守恒。

该置换对动态 action 特征的条件交换性弱于正式设计，因此只用于开发性泄漏/过拟合
诊断，不生成确认性 p 值。

## 7. 指标

预测指标：

- cross-fitted HABS reduction；
- 95% repo->program bootstrap CI；
- horizon NLL 与 calibration error；
- 5 个 outer folds 的方向；
- feature coverage 与 missingness；
- per-tool 与 per-repo 贡献。

TTL 诊断使用候选集：

```text
0, 100, 250, 500, 1000, 2000, 5000, 10000, 30000 ms
```

benefit 扫描：

```text
200, 500, 1000, 2000, 5000 ms
```

对每个 benefit 报告 realized paper utility、benefit-normalized gain、TTL disagreement、
mean TTL 和 zero-TTL rate。另在每个 outer test fold 上允许 test 选择候选 split，形成
明确标注为 optimistic 的 candidate-class HABS/utility headroom。该 ceiling 只能用于
无效性判断。

## 8. 决策规则

实际意义门槛固定为 HABS 5% 与 benefit-normalized utility 5%。

### `CONTINUE_FROZEN_MAIN`

`static` 同时满足：cross-fitted HABS >= 5%，至少 4/5 folds 非负，观测改善高于
shuffle q95，经验上尾 p <= 0.10，且至少一个 benefit 的 optimistic utility headroom
>= 5%。继续原 `MAIN_180`，不修改正式模型。

### `REVISE_ANALYSIS_BEFORE_CONTINUE`

`static` 未满足继续条件，`action`、`stage`、`history` 或 `combined` 至少一个满足同样
的预测稳定性和负对照条件，并且存在 >= 5% optimistic utility headroom。继续采集前
必须冻结新的特征解析、置换与多重检验计划；原 static 主检验继续保留。

### `REVISE_MODEL_BEFORE_CONTINUE`

没有 cross-fitted 特征族满足条件，但 optimistic candidate class 的 HABS 或 utility
headroom 达到 5%。这表示数据可能含有决策空间，当前浅模型或样本不足以稳定捕获。

### `FUTILITY_STOP`

所有特征族的 optimistic candidate-class HABS headroom 均低于 5%，并且所有 benefit
下的 optimistic normalized utility headroom 均低于 5%。暂停当前 ML 路线。

### `INCONCLUSIVE`

其余组合。结果不足以支持修改冻结计划，也不足以形成 clear futility；是否继续
`MAIN_180` 由资源约束决定。

输入完整性、标签守恒或 cross-fitting 隔离失败时输出 `INVALID`，禁止据此决策。

## 9. 可重复性

输出目录必须全新且不可覆盖，保存 resolved config、合并后的 pilot events、fold
assignment、每个 feature family 的 cross-fit 与 shuffle 结果、TTL 诊断、环境信息、
输入/源码哈希和最终报告。所有随机种子由配置冻结。
