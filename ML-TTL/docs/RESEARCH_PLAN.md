# ML-TTL：面向多轮 LLM Agent 的条件生存预测与 TTL 优化

## Material Passport

- Origin Skill: academic-research-suite
- Origin Modes: deep-research scoping + experiment-agent plan
- Origin Date: 2026-07-28
- Verification Status: ANALYZED
- Version Label: ml_ttl_research_plan_v3_stage_a_hold
- Primary Source: `../../2511.02230v6.pdf`
- Completed Probe: `../results/e0a/ML_TTL_PROBE_REPORT_20260728.md`
- Completed Real-Operation Bridge: `e0c/VALIDATION.md`

## 1. 可行性结论

这个研究方向可行，但结论需要写成条件命题：

> 当同一工具内部存在决策时可观测、时间外稳定、能够改变最优 TTL 的任务属性时，
> 条件 ML 有机会在相同 Continuum 效用函数下优于 per-tool ECDF。

任务属性无需表现为特别清晰的二元标签。真实收益要求它同时满足四个条件：

1. **可观测**：TTL 决策发生时已经能够取得；
2. **可预测**：在 program-level、chronological 测试集上仍能解释复用间隔；
3. **决策相关**：分布变化足以让最优 TTL 发生改变；
4. **收益覆盖成本**：效用增量能够覆盖模型推理、特征采集和错误决策成本。

属性打乱后收益降至 `-0.039 ms/event`，说明 toy 中的收益来自条件信息。E0b 已完成
属性噪声、分布重叠和样本量扫描；E0c 进一步在真实本地 `rg` 操作上验证了选择性
门控。sealed s00-s02 Stage-A 已完成：oracle headroom 为 8.519%，validation 候选增益
低于 permutation q95，门控回退 ECDF；绕过门控的 post-hoc test 候选为
`-29.6296 ms/event`。该结果支持安全 fallback 的必要性，尚未支持条件 ML 的正收益。

## 2. 论文 TTL 模块与准确缺口

Continuum 在 §4.1-4.2 将 TTL 写成以下优化问题
（[论文](../../2511.02230v6.pdf)，PDF p.5-7）：

\[
\tau^*=\arg\max_\tau
P(D\le\tau\mid f)
\left[T\eta+\mathrm{PrefillReload}(r)\right]-\tau.
\]

其中：

- \(D\) 是当前 LLM 请求完成到同程序下一请求到达的复用间隔；
- \(f\) 是工具名；
- \(T\) 是历史被驱逐请求的平均排队时间；
- \(\eta\) 是 workload-level memoryfulness；
- \(\mathrm{PrefillReload}(r)\) 是 cache miss 后的重建或加载时间。

论文使用同名工具的历史样本 \(S[f]\) 构造 ECDF：

\[
\widehat F_f(\tau)=
\frac{1}{|S[f]|}\sum_{d\in S[f]}\mathbf 1[d\le\tau].
\]

候选动作是历史中所有不同 duration 与 \(\tau=0\)。工具历史不足时依次回退到
全局 ECDF 和固定指数分布，阈值为 \(K=100\)（论文 PDF p.7）。

该设计隐含一个关键假设：

\[
P(D\mid f,x)=P(D\mid f),
\]

其中 \(x\) 可以是参数规模、payload、turn、后端、重试、近期时延和系统状态。
论文 Appendix D 也明确承认历史分布需要足够稳定，后端竞争或外部 API 突变会产生
次优 TTL（论文 PDF p.19）。

ML-TTL 最干净的研究切口，是保留原优化器并替换概率估计器：

\[
\widehat F_f(\tau)
\quad\longrightarrow\quad
\widehat F_\theta(\tau\mid f,x).
\]

## 3. 对话、复现与 toy 测试总结

### 3.1 对话形成的核心假设

同名操作在不同任务属性下可能具有不同的耗时分布。论文将这些样本混合后只产生
一个工具级 TTL，容易形成折中决策。条件 ML 可以利用任务属性，为每次调用产生
不同的完成概率曲线，再使用同一公式选择 TTL。

### 3.2 已完成 toy probe

受控实验让所有事件共享工具名 `database_query`：

- 小任务平均耗时 50 ms；
- 大任务平均耗时 400 ms；
- 命中收益固定为 200 ms；
- per-tool ECDF 与条件生存树共享数据、候选 TTL 和效用。

结果见
[ML_TTL_PROBE_REPORT_20260728.md](../results/e0a/ML_TTL_PROBE_REPORT_20260728.md)：

| 指标 | per-tool ECDF | 条件 ML | 变化 |
|---|---:|---:|---:|
| 平均论文效用 | 13.17 ms/event | 48.87 ms/event | +35.70 ms/event |
| 命中率 | 38.97% | 44.56% | +5.59 pp |
| 平均 TTL 成本 | 64.77 | 40.25 ms/event | -24.52 ms/event |
| Decision regret | 35.80 | 0.10 ms/event | -99.72% |
| Brier score | 0.1794 | 0.0575 | -67.96% |

20/20 seeds 取得正收益。ECDF 为全部任务选择约 64.77 ms；ML 为小任务选择
约 80.75 ms，为大任务选择 0 ms。属性打乱对照的收益为
`-0.039 ms/event`，95% CI 为 `[-0.118, 0.000]`。

toy probe 提供了“条件信息可能转化为 TTL 效用”的存在性证据。清晰二元属性与
生成分布高度匹配，因此它接近模型可达到的理想上界。

### 3.3 当前复现对研究方向的补充

本地 Continuum 复现给出了两个重要边界：

- 高 KV 压力的 4-seed 回放中，Adaptive TTL 的 mean JCT speedup 为
  `1.2081x`，但 55.27% pinned block-ms 没有形成复用，平均发生 43.75 次
  forced release。见
  [复现报告](../../offload/experiments/results/CONTINUUM_V3_DIAGNOSTIC_OPTIMIZATION_20260718.md)。
- SWE-Bench 文本的 2-seed 合成 gap 回放得到 `1.2446x` mean JCT speedup，
  同时有 56.18% pinned block-ms 未复用，平均发生 59.5 次 forced release。见
  [验证报告](../../offload/experiments/results/CONTINUUM_SWEBENCH_TTL_VALIDATION_20260726.md)。
- native CPU offload 隔离实验中，connector 已提供相同 cache hit 后，GPU TTL
  没有产生边际 cache 收益；使用实测 native restore cost 时，控制器为全部 24 个
  continuation 选择 \(\tau^*=0\)。见
  [offload 报告](../../offload/experiments/results/CONTINUUM_NATIVE_OFFLOAD_ISOLATION_20260723.md)。

这些结果说明 TTL 仍有优化空间，也提醒我们区分三类问题：

1. duration/CDF 预测误差；
2. 多个 pin 之间的 KV 容量竞争；
3. native offload 或自然 prefix retention 已经覆盖的收益。

第一篇 ML-TTL 工作应先隔离第 1 类问题。第 2、3 类作为系统扩展与边界实验。

## 4. Research Question Brief

### 4.1 推荐题目

**Selective ML-TTL: Predictability-Gated Conditional Cache Retention for
Multi-Turn LLM Agents**

中文题目：**面向多轮 LLM Agent KV 缓存保留的可预测性门控条件 TTL**

### 4.2 主研究问题

> 在多 Agent continuation cache 中，系统能否利用决策时可见的任务结构、工作流
> 阶段和系统压力识别条件建模具有正决策价值的请求，并通过 ECDF fallback 的
> 选择性 ML-TTL，在混合 workload 中降低 TTL decision regret，最终改善 JCT、
> 吞吐量和 GPU KV 容量？

### 4.3 子问题

1. 工具参数、程序进度、近期历史和系统状态何时提供 action-relevant 条件信息？
2. 策略级门控能否识别 benefit-eligible 请求，并将其余请求回退到强 ECDF？
3. 选择性策略能否提高 held-out realized utility，同时控制 null activation 和校准？
4. 收益在属性缺失、稀有工具、漂移和不同 KV 压力下是否稳定？
5. 离线效用改善能否在真实 GPU 调度中降低 JCT、wasted pin 和 forced release？

### 4.4 FINER 评估

| 维度 | 分数 | 理由 |
|---|---:|---|
| Feasible | 4/5 | 已有 Continuum 实现、复现平台与 toy probe；真实 trace 字段仍需补齐 |
| Interesting | 5/5 | 直接针对论文明确承认的稳定性与泛化限制 |
| Novel | 4/5 | 条件 survival 与 decision regret 的组合具有潜力；需正式文献检索确认 |
| Ethical | 5/5 | 系统实验不涉及人体研究；需保护真实工具参数中的敏感信息 |
| Relevant | 5/5 | 直接影响 agent serving 的 KV 利用率、延迟与吞吐 |
| **平均** | **4.6/5** | 适合继续推进 |

### 4.5 范围

**主线范围：**

- 下一次逻辑复用间隔的条件分布；
- 与论文完全一致的 TTL 候选集与效用；
- 稀疏工具、删失、漂移和校准；
- 固定调度器下的离线与闭环 A/B。

**第二层扩展：**

- 实际驻留成本 \(\min(D,\tau)\)；
- no-pin 自然驱逐时间；
- native offload 的 exposed resume stall；
- capacity shadow price 与多 cache 联合选择。

**暂不进入主线：**

- 直接用强化学习联合改变整个 scheduler；
- 同时替换效用、预测器、优先级与容量策略；
- 使用事后变量预测当前 TTL；
- 将合成效用增量直接换算为真实 JCT 增量。

## 5. 数学抽象

### 5.1 状态、动作与结果

对第 \(i\) 个工具调用，在 LLM 请求结束并准备 pin KV 时定义：

\[
S_i=(G_i,X_i,L_i,K_i,B_i),
\]

其中：

- \(G_i\)：工具名；
- \(X_i\)：payload、参数、turn、agent、repo、近期调用历史；
- \(L_i\)：queue depth、free blocks、arrival rate 等决策时系统状态；
- \(K_i\)：KV block 数量；
- \(B_i\)：一次增量 cache hit 能够节省的关键路径时间。

动作是有限候选集中的 TTL：

\[
A_i=\tau_i\in\mathcal A_i,\qquad 0\in\mathcal A_i.
\]

结果变量包括：

- \(D_i\)：下一次可复用请求到达的间隔；
- \(J_i\)：reuse、terminal、cancel、timeout 等事件类型；
- \(C_i\)：trace 观察截止时间；
- \(Y_i=\min(D_i,C_i)\) 与删失指示量。

TTL 到期后仍应记录后续逻辑事件。TTL 到期属于策略动作，trace 截止才属于统计删失。

### 5.2 Paper-faithful 目标

令：

\[
B_i=T\eta+\mathrm{PrefillReload}(r_i).
\]

单事件已实现论文效用写为：

\[
r_i^P(\tau)=
B_i\mathbf 1[J_i=\mathrm{reuse},D_i\le\tau]-\tau.
\]

条件期望为：

\[
U_i^P(\tau\mid S_i)=
B_iF_i^{R}(\tau\mid S_i)-\tau.
\]

ML 预测条件 cumulative incidence：

\[
\widehat F_\theta^{R}(\tau\mid S_i)
=P_\theta(J_i=\mathrm{reuse},D_i\le\tau\mid S_i),
\]

然后使用与论文相同的优化器：

\[
\widehat\tau_i=
\arg\max_{\tau\in\mathcal A_i}
B_i\widehat F_\theta^{R}(\tau\mid S_i)-\tau.
\]

### 5.3 ECDF 的 ERM 解释

固定工具与收益 \(B\) 后，Continuum 的 ECDF 选择等价于最小化经验损失：

\[
\ell(\tau;D)=\tau-B\mathbf1[D\le\tau].
\]

因此，per-tool ECDF 是一个很强的工具级 ERM baseline。ML 的可识别增量来源于
同一工具内部的条件信息，不应依靠削弱 ECDF 实现来获得优势。

### 5.4 上下文信息的价值

令 \(Z=G\) 表示论文可见信息，\(X\supset Z\) 表示 ML 可见信息，则：

\[
\mathbb E\left[\max_\tau\mathbb E[r(\tau)\mid X]\right]
\ge
\mathbb E\left[\max_\tau\mathbb E[r(\tau)\mid Z]\right].
\]

严格增益要求同一工具下有正概率的上下文拥有不同最优 TTL，并且最优与次优动作
之间具有正 utility margin。某个特征即使能提高 duration 预测精度，只要没有改变
最优动作，TTL 效用仍可能保持不变。

### 5.5 第二层目标

通过主线实验后，再研究更真实的驻留成本：

\[
U_i^O(\tau\mid S_i)=
B_iF_i^R(\tau\mid S_i)
-c_iK_i\int_0^\tau S_i(u\mid S_i)\,du.
\]

如果无 pin 时 cache 会在 \(E_{0,i}\) 时刻自然驱逐，增量命中概率应使用：

\[
P(E_{0,i}<D_i\le\tau\mid S_i).
\]

该扩展可以解释轻载、native offload 和自然 prefix cache 下 TTL 边际收益接近零的
情况。它必须单独消融，避免将新效用的收益归入 ML 预测器。

## 6. 模型与损失

### 6.1 推荐模型阶梯

1. **Conditional survival stump/tree**：可解释基线，延续当前 toy；
2. **Gradient-boosted discrete-time hazard**：真实 trace 主模型，适合表格型特征；
3. **Hierarchical survival model**：共享 global、tool family 和 per-tool 信息，处理冷启动；
4. **Multi-output MLP**：仅在数据规模足够后使用；
5. **Online calibration + drift detector**：部署阶段更新校准并触发 fallback。

模型应输出候选 TTL 上的条件 CDF 或 hazard。直接 duration MSE 可以保留为对照，
其条件均值不足以唯一确定每个 TTL 前的完成概率。

### 6.2 推荐损失

离散时间 competing-risk 模型输出 continue、reuse、terminal/cancel 的 hazard。
推荐训练目标为：

\[
L=L_{\mathrm{survival\ NLL}}
+\alpha L_{\mathrm{Brier}}
+\beta L_{\mathrm{decision}}.
\]

- Survival NLL：处理完整事件和右删失；
- Brier：约束实际候选 TTL 上的概率校准；
- Decision loss：强调不同 TTL 效用发生交叉的区域。

研究顺序应先使用 NLL+Brier，确认概率模型有效；decision loss 作为独立消融加入。
输出 CDF 需要满足随 TTL 单调不减，可使用统一 hazard 模型或后处理校准保证。

### 6.3 安全回退

以下情况回退到 rolling ECDF、global prior 或 \(\tau=0\)：

- unseen tool 或超出训练支持的参数；
- 预测置信区间过宽；
- drift detector 触发；
- 推理超时；
- measured exposed benefit 低于保留成本；
- GPU 压力超过预设安全阈值。

## 7. 数据设计

### 7.1 每个工具事件需要记录的字段

| 类别 | 字段 |
|---|---|
| 标识 | program/task/request/tool_call ID、tool name/version、agent version |
| 时间 | LLM finish、tool start/finish、next-request arrival、timeout/cancel |
| 任务属性 | 参数长度、payload 大小、URL domain、repo/language、timeout、重试 |
| 程序进度 | turn、累计 turns/tokens、过去工具序列、过去 duration |
| KV 状态 | prompt tokens、KV blocks、cached/computed tokens、prefix key |
| 系统状态 | queue depth、running/pinned requests、free blocks、JPS、batch |
| offload | store/load submit/finish、GPU-ready、first-token、exposed stall |
| 结果 | reuse、terminal、cancel、duration、queue wait、JCT、task success |

论文当前将前一请求 finish 到下一请求 arrive 的间隔记作工具执行时间
（论文 §5.1，PDF p.8）。本研究应将它准确命名为 **reuse gap**，并显式区分工具执行、
client 处理、网络、backpressure 和重试时间。

### 7.2 数据切分

- program-level chronological 60/20/20 train/validation/test；
- 同一 program、repo、endpoint 和模板不能跨切分；
- 额外保留 unseen-tool、unseen-repo 和最新时间窗；
- target encoding 只能读取当前决策时刻以前的数据；
- 系统 replay 在切分或 phase 边界 drain queue，避免状态串扰。

## 8. 分层实验设计

### E0：受控存在性证明，已完成

**问题**：条件信息能够改变最优 TTL 时，ML 是否存在决策收益？

**结果**：`+35.70 ms/event`，负对照 `-0.039 ms/event`。该阶段通过。

### E0b：任务属性需要多强

该实验已完成并通过冻结 gate。

扫描变量：

- feature flip/missing rate：0%、10%、20%、30%、40%、50%；
- fast/slow mean ratio：1、1.5、2、4、8；
- duration CV：0.25、0.5、1、2；
- train samples：20、50、100、500、2,000；
- benefit \(B\)：50、100、200、400 ms。

固定内容：相同事件、候选 TTL、效用和测试集。输出 ML gain、95% CI、Brier、regret、
TTL disagreement 与 split/fallback rate。

预期产物是一张“属性可预测性 × 分布异质性”的收益相图。50% feature flip 和
mean ratio=1 应接近零收益；信号增强时收益应整体单调增加。若曲线不满足这一机制
预期，应先检查泄漏、验证门控和候选集实现。

### E0c：真实工具操作与选择性门控，已完成

**问题**：同名真实 search 操作具有可观测 scope 异质性时，策略级门控能否只在
条件 TTL 有价值的事件上启用，并对 feature-unknown 事件回退到 ECDF？

E0c v1 暴露 per-scope maximum-gain gate 在小 validation 上过度保守。前瞻冻结的
v2 使用独立 corpus、120 blocks、coverage-weighted policy permutation 和
72/24/24 chronological split。主上下文结果为：

- held-out gain `1.4056 ms/event`，95% CI `[0.4501, 2.3513]`；
- benefit-normalized gain `9.93%`；
- oracle headroom `10.31%`，捕获率 `96.34%`；
- gate coverage `38.89%`，independent-null activation `4.30%`；
- unknown 事件精确回退，keep=0 gain 为 0。

状态为 `READY_FOR_SEALED_STAGE_A`。该结果属于受控真实工具机制证据，不能外推为
SWE-Bench、GPU KV capacity、JCT 或 throughput 改善。

### E1：真实 trace 可预测性门槛

**问题**：真实决策时特征是否包含工具名之外的稳定信息？

比较：

- paper per-tool/global/static ECDF，\(K=100\)；
- rolling、recency-weighted、hierarchical ECDF；
- duration MSE regression；
- survival tree；
- gradient-boosted discrete hazard。

特征消融：

1. tool name；
2. `+` task arguments/payload；
3. `+` turn/program history；
4. `+` recent latency/backend；
5. `+` decision-time system state。

主要指标：survival NLL、integrated Brier score、候选 TTL calibration。

Go 条件：

- 条件 ML 相对最强 ECDF 的 IBS 至少改善 5%，95% CI 下界大于 0；
- 时间外 calibration 没有明显恶化；
- conditional oracle 相对 ECDF 仍有至少 5% benefit-normalized utility headroom；
- feature permutation 后的效用增量置信区间包含 0。

若无法通过，停止复杂 ML 路线，继续研究 rolling ECDF 或容量控制。

**s00-s02 Stage-A 结果（2026-07-29）**：

- 291 events、30 programs、261 observed reuse gaps；17/7/6 programs 按预定
  train/validation/test split；
- validation candidate gain `34.9206 ms/event`，permutation q95
  `42.8571 ms/event`，candidate adjusted p `0.128`；
- 门控未激活，部署策略 test gain 为 0；test-selected oracle headroom 为 `8.519%`；
- 绕过门控的 post-hoc candidate test gain 为 `-29.6296 ms/event`，95% CI
  `[-65.7407, 1.8519]`；
- 状态 `HOLD_AND_DIAGNOSE`，暂停 s03-s05。完整解释见
  [SELECTIVE_STAGE_A_VALIDATION.md](e1/SELECTIVE_STAGE_A_VALIDATION.md)。

### E2：公平离线 TTL 决策

**问题**：更好的概率预测是否产生更好的 TTL 动作？

所有方法共享：

- train/validation/test events；
- 候选 TTL；
- \(B_i\)、TTL cap 和 tie-break；
- 原论文效用；
- 同一 scheduler trace。

Baselines：

- TTL=0、最佳 static TTL；
- 论文 fixed/global/per-tool ECDF；
- rolling/hierarchical ECDF；
- context-binned ECDF；
- duration regression；
- conditional oracle 与 clairvoyant duration oracle。

主指标是 held-out realized paper utility。辅助指标包括 decision regret、TTL
disagreement、hit rate、mean TTL、wasted occupancy 与模型推理开销。

Go 条件：

- ML utility gain 的 program-cluster 95% CI 下界大于 0；
- 暂定实际意义门槛为 \(B\) 的 5%，正式值根据 pilot 预注册；
- 至少消除 25% conditional-oracle regret；
- shuffled-feature 与 shuffled-label 对照没有正增益；
- macro-tool 和 micro-event 两种统计方向一致。

### E3：冷启动、噪声与漂移

实验维度：

- 每工具样本数：0、1-9、10-49、50-100、100 以上；
- leave-one-tool-out 与 unseen tool family；
- 参数缺失/噪声：10%、25%、50%；
- 突发漂移：duration \(\times0.5\)、\(\times2\)；
- 渐进漂移与 fast/slow mixture 变化；
- frozen ML、online-calibrated ML、rolling ECDF。

报告 fallback 比例、恢复时间、最坏分组 regret 和校准。ML 在 OOD 下必须保持
容量可行，并允许保守回退。

### E4：GPU 闭环 A/B

第一轮只比较：

| Arm | Estimator | Utility | Scheduler/Capacity Policy |
|---|---|---|---|
| A | paper ECDF | paper Eq. (2) | 固定 |
| B | best conditional ML | paper Eq. (2) | 与 A 相同 |

矩阵：

- GPU-only：低、临界、高 pressure；
- high pressure + native CPU offload；
- 至少两档 KV capacity；
- 相同 workload seeds，至少 5 seeds；
- ABBA 或 phase-order rotation。

主系统指标：mean/P95/P99 JCT、steps/min、SLO goodput。

机制与安全指标：cache hit、computed/reload tokens、queue wait、pinned/wasted
block-ms、expired/forced release、exposed resume stall、scheduler P50/P99
overhead、OOM、fairness 和 task success。

Go 条件：

- 高 pressure 下 mean JCT 至少改善 5%；或 wasted block-ms/forced release
  至少下降 20%，且 JCT 非劣；
- 低 pressure 与 native offload 的 mean JCT 非劣界为 2%；
- P95/P99 没有明显回退；
- OOM、deadlock 和容量违规为零；
- ML 推理开销低于原 scheduler wall time 的 10%。

### E5：真实 Agent 验证

使用真实可变 turns 和工具执行，覆盖 SWE-Bench-Verified、BFCL 与 OpenHands。
program 全程绑定同一策略，按 GPU replica 或 switchback 时间块随机化。

主结论需要满足：

- program-cluster 95% CI 显示 JCT/goodput 优于完整 Continuum ECDF；
- pass rate 非劣界为 0.5 个百分点；
- 跨 benchmark、工具、时间窗方向一致；
- p95/p99、fairness、OOM 和 task success guardrail 全部通过。

## 9. 贡献归因消融

主线通过后，再运行以下 2×2：

| Estimator | Paper utility | Occupancy/natural-retention utility |
|---|---|---|
| ECDF | 原论文 baseline | 目标函数增益 |
| Conditional ML | 纯预测器增益 | 联合增益 |

然后单独加入 capacity-aware hard projection。这样可以分别回答：

1. 收益是否来自条件 ML；
2. 收益是否来自成本修正；
3. 收益是否来自容量控制；
4. 三者是否存在稳定交互。

缺少这组消融时，端到端提升只能归因于联合系统，无法说明 ML 单独击败 ECDF。

## 10. 统计分析计划

- 主要抽样单位是 program 或完整 episode；同程序 turns 不能当成独立样本；
- 预测与离线效用使用 program/time-block cluster bootstrap；
- 系统实验对同 seed/trace 使用配对 log-ratio；
- 使用 seed -> program 两层 bootstrap 给出 95% CI；
- 同时报告效应量、CI 与原始分布，避免只报告 p-value；
- 多模型、多 workload 和多分组使用 Holm correction；
- micro-event 与 macro-tool 两套结果同时报告；
- 在查看正式 test 结果前冻结主指标、阈值、切分与排除规则；
- 5 seeds 只提供基础方向证据，正式样本量由 pilot cluster variance 和 MDE 决定。

## 11. 主要风险与反证条件

### Critical 边界

1. **真实 trace 没有条件信息**：工具名已经覆盖主要分布差异，ML 缺少增量价值。
2. **标签定义混乱**：reuse gap 混合工具、网络、client 和 backpressure，且缺少 trace ID。
3. **未来特征泄漏**：总 turns、未来 queue wait、实际释放结果进入模型。
4. **系统干扰**：单事件效用无法识别新策略引起的队列和 forced release 反事实。
5. **收益重复计算**：自然 prefix retention 或 CPU offload 已覆盖 miss cost。

### 结果解释表

| 观察 | 解释与决策 |
|---|---|
| 预测指标无改善 | 任务属性信息不足；停止复杂模型 |
| Brier 改善，TTL utility 不变 | 改善未跨越动作边界；停止 decision-focused 扩展 |
| 离线 utility 改善，GPU JCT 不变 | 容量外部性或自然 retention 主导；转向系统目标 |
| 随机切分有效，时间切分失效 | 泄漏或漂移；结论无效 |
| 打乱属性仍有正收益 | 实现不对称、调参泄漏或候选集不一致 |
| 高压有效，轻载回退 | 缺少 natural-retention gate 或压力条件化 |
| GPU-only 有效，native offload 消失 | exposed restore benefit 很小；采用 TTL=0 fallback |
| Oracle headroom 很小 | ECDF 已接近上限；停止 ML 投入 |
| mean JCT 改善，P95/P99 回退 | pin 外部性和公平性未解决 |

### Devil's Advocate Checkpoint 1

**Verdict: PASS WITH MAJOR CONDITIONS**

最强反方观点：toy 数据把可用特征直接设置为生成快慢分布的标签，ML 的胜利在设计中
高度可预期。真实系统中的特征可能无法稳定跨越 TTL 决策边界；即使离线 utility
提升，共享 KV 容量和 native offload 也可能消除端到端收益。

应对方式：将 E0b 与 E1 设为强制 gate；冻结论文目标和 scheduler；报告 oracle
headroom；任何 gate 失败都触发停止或转向非 ML 路线。

## 12. 推荐研究贡献

如果全部主线实验通过，论文可以形成三项贡献：

1. **问题与理论**：把 Continuum per-tool ECDF 解释为工具级 ERM，给出条件信息
   严格产生 TTL value 的条件与 plug-in decision regret 分析；
2. **方法**：提出带冷启动层次共享、删失处理、概率校准和安全 fallback 的条件
   survival TTL estimator；
3. **系统证据**：通过严格冻结目标与调度器的 A/B，证明预测增益在真实 KV 压力下
   能转化为 JCT 或 residency-efficiency 改善。

可选第四项贡献是 capacity-aware hazard value density。它应在前三项获得证据后推进，
防止研究范围过宽。

## 13. 推荐论文结构

1. Introduction：同工具内 action-relevant heterogeneity；
2. Background：Continuum TTL 与 per-tool ECDF；
3. Motivation：真实 trace 可预测性与 toy/negative-control；
4. Formulation：conditional survival、utility 与 regret；
5. Design：模型、层次冷启动、校准、drift 和 fallback；
6. Implementation：tool-call handler 与 scheduler 集成；
7. Evaluation：E0b-E5、强 baseline、消融与统计；
8. Limitations：标签、干扰、offload、共享 prefix 和 OOD；
9. Related Work；
10. Conclusion。

## 14. 推荐执行顺序

1. E0a/E0b 已完成合成存在性与收益边界；
2. E0c 已完成真实本地工具选择性门控桥接；
3. sealed s00-s02 Stage-A 已完成并判定 `HOLD_AND_DIAGNOSE`；
4. 暂停 s03-s05，将 pilot+s00-s02 作为开发集改进 shell AST、competing-risk 模型和
   rolling/hierarchical ECDF 强基线；
5. 本地 Qwen3-8B prefix benefit 已完成开发标定：128--4096 tokens 的 TTFT 节省中位数
   为 5.18--398.83 ms；E1e 容量边界 smoke 测得 1024-token target benefit 90.83 ms、
   等长 victim cost 91.28 ms；
6. E1f 已使用物理 TTL pin 验证不等价值对象的排序空间：概率异质场景相对 LRU 的期望
   TTFT 收益为 51.76 ms，概率与 benefit 排序冲突场景为 39.09 ms，全部物理机制门控
   通过；
7. E1g 已完成 135 个三 Agent 本地 search workflow：条件模型相对 workflow
   hierarchical ECDF 的 Brier 降低 63.85%，utility 增加 4.06 ms/event，5/5 folds
   为正，shuffle p=0.01；
8. E1h 已完成 162 个新 corpus/query/result-driven workflow holdout：conditional Brier
   相对 hierarchical 降低 22.71%，conditional-value 相对 probability-only 增加
   7.71 ms/event，crossed 子集增加 8.10 ms/event，全部 13 项门控通过；
9. E1h 相对 `per-tool ECDF + object value` 的事后增益为 0.62 ms/event，95% CI
   `[-1.89, 2.87]`；下一物理 A/B 将该强基线设为首要比较，防止把 value integration
   的收益归因给 conditional ML；
10. 在 current-vLLM 单卡 Qwen3-8B 上执行冻结 workflow 的物理 TTL 并发 A/B，主指标为
    JCT/throughput，次指标为 TTFT、KV hit、recompute、protected blocks、forced eviction
    和 offload bytes；
11. E1i-0 物理机制 canary 已完成 18 个 trials：selected hit 100%、forced/expired 为 0，
    conditional 相对 per-tool value 少注册 12.5% blocks、少重算 27.9% tokens，14 项门控
    全部通过；
12. E1i-1 已完成 9 个分层模板、54 个真实 TTL physical trials；v2 完整性门全部通过，
    conditional 相对 per-tool value 的 mean JCT 增益为 -4.39 ms（-0.50%），90% CI
    `[-1.61%, 0.17%]`，且多重算 992 tokens，未通过 1% 乐观收益门；
13. Per-tool value 相对 LRU 的探索性 mean JCT 改善为 7.40 ms（0.78%），但 90% CI
    `[-0.28%, 1.98%]`；value-aware residency 仍保留为候选机制，暂不声明 superiority；
14. E1i-1 中 36/36 selected continuation 在模型 TTL 内到达，queue wait 中位数达到
    283--331 ms，只有 14/36 在调度时保有至少 25% prefix；下一步 E1j 实现并验证
    arrival-aware lease handoff，使到达请求在首次 admission 前继续持有已声明缓存；
15. E1j 先用 per-tool value 测量 handoff 的物理 headroom。headroom 超过噪声后才重跑
    conditional 增量；否则研究贡献收敛到 value-aware continuation residency 与
    arrival/scheduling 语义修正。
16. E1j v1 检出压力不足：current expiry 自然保留 2032/2048 tokens，claim 只带来 16
    cached tokens。v2 改用顺序可驱逐压力，8/8 trials 和 9/9 机制门通过；on-time claim
    增加 1040 cached tokens、减少 1040 computed tokens，并将 median JCT 降低 89.15 ms；
    late 请求保持 zero-claim。该结果确认 arrival-to-admission handoff 有物理 headroom。
17. 下一步在 E1i-1 的 9 个冻结 workflow 上比较 `per-tool value + current expiry` 与
    `per-tool value + arrival claim`，共 36 个反向顺序 trials。工作流收益通过后，再在
    开发集标定 conditional action-reliability gate，并在不参与调参的 holdout 上验证。
18. E1j-1 v1 检出并发 pressure 的硬容量溢出：claim 1084 blocks 仅 release 417，且
    current arm 同样发生 forced eviction。v2 改用单序列顺序可驱逐压力，36/36 trials、
    12/12 完整性门和 4/4 性能门通过；arrival claim 将 mean JCT 降低 55.60 ms，平均
    相对改善 6.21%，90% cluster CI `[2.73%, 9.96%]`，并减少 11184 recomputed tokens。
19. 下一阶段进入 conditional action-reliability gate：开发集上标定不确定性与
    selection-conflict 回退，冻结后在 holdout 比较 gated conditional、raw conditional
    和 per-tool value；离线门通过后才执行 arrival-claim runtime 的物理三臂 A/B。
20. E1k-0 从 E1g out-of-fold development 冻结 1.0 ms advantage threshold；开发集 70
    个 selection conflicts 中没有 harmful conflict。E1k-1 在 162 个 E1h workflow 上
    触发 0 次 fallback，未捕获 `workflow-0067`，harmful recall 为 0%，gated 相对
    per-tool gain 为 0.616 ms/event，95% CI `[-1.864, 2.932]`，停止物理三臂 A/B。
21. 下一步 E1l 新建 reliability development stress set，分层产生 harmful/beneficial
    conflicts，使用 nested OOF 标定 runner-up margin、支持度和 ensemble disagreement；
    冻结后必须使用新的 corpus/query seed 与 workflow holdout。E1h 仅保留为诊断集。

最重要的停止规则是：真实 trace 上若没有时间外条件信息，或 oracle 相对强 ECDF
没有足够 headroom，就不继续增加模型复杂度。

## AI Assistance Disclosure

本研究计划由 Codex 协助整理。论文公式、页码、复现结果与 toy probe 数值来自文中
列出的本地材料；正式研究与投稿前应由研究者逐项复核，并补充系统性相关工作检索。
