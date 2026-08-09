# E1 v2：SWE-Bench 任务属性与 TTL 复用间隔可预测性

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: experiment specification and method revision
- Origin Date: 2026-07-28
- Verification Status: METHOD_REVISED_AFTER_PILOT_B0_V2_AND_REPAIR_CANARY_VERIFIED
- Version Label: e1_protocol_v2
- Audit Config: `../../experiments/e1/configs/audit.json`
- Frozen v1 Pilot: `../../experiments/e1/configs/replay_pilot.json`
- Development v2 Pilot: `../../experiments/e1/configs/replay_pilot_v2.json`
- E1c Final Canary:
  `../../results/e1c/e1c_20260728_canary_qwen3_8b_single_4090_step10_reaudit_v4`
- E1c DGP: `qwen3_soft_nothink_obs2k_v3`
- E1c Repair Canary:
  `../../results/e1c/e1c_20260728_pilot_repair_canary_qwen3_8b_single_4090_v3`
- Main Config: `../../experiments/e1/configs/main.json`

## 1. 研究问题与估计目标

E1 检验：对于 SWE-Bench agent 的同名工具调用，TTL 决策时已经可见的任务静态
属性，能否稳定预测下一次已观测复用请求的间隔？

论文基线按工具名维护经验 CDF：

\[
\widehat F_f(\tau)=\frac{1}{|S[f]|}
\sum_{d\in S[f]}\mathbf 1[d\le\tau].
\]

E1 v2 检验条件分布：

\[
\widehat F_\theta(\tau\mid f,x_{task}),
\]

其中 \(x_{task}\) 只包含任务开始时已知的静态属性。v2 的估计目标是
`reuse_gap_distribution_conditional_on_observed_reuse`。terminal、cancelled 和
censored 事件继续保存在 canonical trace 中，但不进入本阶段的模型训练和评分。
终止概率需要单独的 cure/competing-risk 模型，留到扩展实验。

E1 只检查离线可预测性。TTL 效用属于 E2，GPU 调度和 JCT 属于 E4。

## 2. v1 Pilot 暴露的问题

2026-07-28 的冻结 v1 replay pilot 得到：

- validation 只有 9 events、1 program、1 repo；
- 23 个候选中选出 `problem_chars>1589.0`；
- 测试 IBS 表观改善为 -1.435%；
- 单次 shuffle 表观改善为 -6.794%；
- 固定 shuffle 上的 cluster bootstrap CI 未覆盖 0。

单次 shuffle 的 bootstrap CI 衡量固定排列下的测试样本波动，无法表示随机排列产生
的零分布。`pipeline_integrity` 同时被硬编码为真，失败状态无法区分数据完整性、选择
校准和模型表现。v2 专门修复这些问题，旧配置与旧结果保持冻结。

## 3. 数据与标签

所有 E1 实验固定使用 SWE-Bench Verified。任务标识、仓库和问题描述来自本地 500
条 Verified 记录。对程序 \(p\) 的第 \(i\) 个可复用请求，标签定义为：

\[
D_{p,i}=t^{arrive}_{p,i+1}-t^{finish}_{p,i}.
\]

主实验要求两个时间戳均由服务器观测，且
`duration_origin=measured_server_inter_request`。

实测 adapter 对每个 assistant response 先完成 request-ID 对齐，再为恰好包含一个
fenced-bash action 的 response 生成 TTL 事件。每个程序必须满足：

- arrival 数等于 departure 数；
- scheduler request ID 与 trajectory response ID 完整、有序、一一对应；
- valid-action 数等于 canonical event 数；
- 所有 departure 早于下一次 arrival；
- scheduler job、trajectory 和 SWE-Bench instance 一一对应。

任何 ID 或 timing mismatch 会跳过完整程序，并使 integrity/readiness gate 失败。
无 action response 会按原 request 索引记账并跳过，不会生成工具 TTL 决策；同程序
其他 valid-action 事件继续保留。主采集禁止 positional fallback。

## 4. 数据源阶段

### E1a：来源审计

当前本地来源状态：

| 数据源 | 规模 | 标签状态 | 用途 |
|---|---:|---|---|
| Continuum replay | 48 programs、432 gaps | lognormal 生成 | 负对照 |
| SWE-agent trajectories | 80,036 trajectories | 无逐步时间戳 | 特征设计 |
| 论文 vLLM/Continuum results | 各 500 jobs | 作业级 JCT | 背景结果 |
| 新 scheduler bundle | 待采集 | server 实测 | E1 main |

### E1b v2：方法开发负对照

replay 的任务文本真实，gap 与任务属性独立生成。v2 pilot 用于检查 selector 假阳性、
置换实现、分层 split、refit、metrics、报告和 provenance gate。该运行发生在 v1 结果
已经可见之后，永久标记为方法开发，不能提供真实 gap 证据。

### E1c：分阶段实测采集

E1c 先在单张 RTX 4090 上依次执行 smoke、canary 和 pilot。前三阶段只评估采集链路、
精确关联、字段覆盖、有效 gap 产率与单卡稳定性，不能形成 ML 收益结论。pilot 完成
后，根据盲化的 `gaps/program` 冻结 main 为 180 或 225 个任务，并冻结 repo、时间、
负载 block、特征、split 和代码哈希。

原始 5-task canary 的最终有效审计版本固定为
`e1c_20260728_canary_qwen3_8b_single_4090_step10_reaudit_v4`。它使用 bundle audit v4
保留 42 个 valid-action events 和 37 个 reuse gaps，并得到
`TRACE_CANARY_PASS`；冻结的 `reaudit_v3` 只保留为方法演进记录。

pilot b0 v2 随后在 82 个 responses 中观测到 10 个 length/no-action responses，另有
1 个 context failure。虽然其有效事件形成 63 个 reuse gaps，完整性 gate 仍判定为
失败。根因审计显示，length responses 均耗尽在 Qwen3 默认 thinking 中；context
failure 来自超时命令的 366,010-character 输出绕过普通观察截断，使下一请求达到
109,431 input tokens。

后续真实采集冻结到 DGP `qwen3_soft_nothink_obs2k_v3`：system prompt 使用
`/no_think`，普通和 timeout observation 都只保留首尾各 1,000 字符，总输出 cap 为
2,000 字符；completion budget 与 16,384-token model context 保持不变。repair
canary 已在 5 个任务和 5 个 repo 上获得 50 个 valid actions、45 个 reuse gaps、0 个
invalid actions、0 个非空 thinking blocks 和 0 个 context failures，全部 manifest
output hashes 复核通过。

观察截断会改变后续 agent 可见状态和动作分布，因此 pilot v2 与 v3 不能合并。三个
pilot block 默认读取 `pilot_b0_single_4090_v3.json`、
`pilot_b1_single_4090_v3.json` 和 `pilot_b2_single_4090_v3.json`，且必须在 repair
canary pass 后依次采集。上述记录只支持采集链路与 DGP 修订，不能用于 TTL 收益判断。

E1a 对 pilot bundle 重新审计并达到 measured bundle ready，E1b v2 完成负对照校准，
随后才允许执行一次 confirmatory main。主结果只读取通过 gate 的新 server timestamps
与对应 trajectory。单卡阶段定义、命令和输出布局见
[E1C_COLLECTION.md](E1C_COLLECTION.md)。

## 5. 特征族

主检验只使用任务静态特征：

- `problem_chars`；
- `problem_lines`；
- `problem_code_fences`。

action、turn、context 和 prior-gap 特征保留在 canonical trace，暂不进入主模型。它们
具有程序内时间结构，需要单独的受限置换和多重检验校正。raw command 只保存
SHA-256。

gold patch、test patch、评测状态、当前 gap、下一 arrival 和 TTL 后产生的状态均禁止
成为特征。

## 6. 切分与目标总体

v2 主估计目标是已观察仓库内的未来程序。每个 repo 内按 SWE-Bench `created_at`
排序 program，再执行 60/20/20 train/validation/test 划分：

- 同一 program 只能出现在一个 split；
- repo 可以跨 split，因为目标是同一仓库分布中的未来任务；
- repo 未见泛化需要独立的 leave-repo-out 敏感性实验；
- test 只在模型、阈值和超参数冻结后使用。

这种分层方式缓解 SWE-Bench 的 repo 数少且规模不均衡问题。Django 占比较高，最终
CI 因此使用 repo→program 两层 bootstrap，保留 program 内全部 event×horizon。

## 7. 模型与两阶段置换

### 7.1 论文基线

论文 cold-start 顺序固定为：

1. `|S[f]| > 100` 时使用 per-tool ECDF；
2. 工具历史不足且 `|S| > 100` 时使用 global ECDF；
3. 全局历史不足时使用均值 1,000 ms 的固定指数分布。

### 7.2 条件模型

使用 depth-one hierarchical empirical survival tree。候选分支同时满足最小 event、
program 和 repo 数。叶节点 CDF 通过 branch prior 和 tool prior 向论文基线收缩。

选择完成后，冻结 split，并用 train+validation 重新拟合论文基线和条件模型，再对
test 评分。

### 7.3 Calibration permutations

每次置换在各 data split 内，以完整 program 特征轨迹为单位，只在相同
`tool sequence × outcome sequence × length` 的程序间交换。标签、工具、event ID 和
split 保持不变。

对每次 calibration permutation 重新搜索全部候选，记录 validation 上最佳 HABS
改善 \(G_b\)。有效选择阈值为：

\[
c=\max(0.01,q_{0.95}(G_1,\ldots,G_B)).
\]

实际模型严格要求 \(G_{obs}>c\)。v2 pilot 使用 199 次；main 使用 999 次。两者均保存
seed、assignment hash 和每次最佳候选。

### 7.4 Evaluation permutations

使用与 calibration 完全不重叠的 seed 流，固定阈值 \(c\)，每次重新执行
train/validation 选择、train+validation refit 和 test 评分，形成零分布 \(T_b\)。

单侧经验 p 值为：

\[
p_{upper}=\frac{1+\sum_b\mathbf 1[T_b\ge T_{obs}]}{B+1}.
\]

v2 pilot 使用 199 次；main 使用 1,999 次。199 次只用于开发 smoke，main 的最小 p
分辨率为 0.0005。

## 8. 指标与统计

主要指标命名为 horizon-averaged Brier score (HABS)：在预注册 horizons 上等权平均
binary Brier loss。它没有按时间间隔积分，因此不再使用 IBS 名称。

辅助指标包括：

- horizon binary NLL；
- horizon calibration error；
- validation 候选和置换校准阈值；
- permutation p 值与 null model-selection rate；
- candidate-class headroom，仅作为 test-selected 乐观诊断。

主模型的 95% CI 使用 repo→program hierarchical bootstrap。test 少于 10 个 repo 时
不允许产生确认性 Go 判定。

## 9. Integrity 与 Readiness

`integrity.passed` 由实际检查聚合生成：

- canonical event 非空且 ID 唯一；
- dataset 精确等于 `swebench_verified`；
- source ID 与配置一致；
- duration provenance 已知；
- reuse duration 为正；
- split program 无交叉；
- extraction event count 一致；
- mismatch、skipped 和 warning 均为零；
- permutation 保持标签，seed 唯一且两阶段不重叠。

Main readiness 还要求：

- 至少 1,000 个 observed reuse gaps；
- 至少 100 个 programs、10 个 repos；
- train/validation/test 至少 50/20/20 个 programs；
- validation/test 至少 5/10 个 repos；
- 所有 duration 均为 server measured inter-request gap。

## 10. Gate 与状态

负对照检查：

1. integrity 通过；
2. 合成来源无法获得主结论资格；
3. 观测 HABS 改善绝对值不超过 5%；
4. 观测结果与 permutation null 相容；
5. null 改善 q95 小于 5%；
6. null model-selection rate 不超过 6%；
7. validation 至少有 5 个可置换 programs。

状态分为 `INTEGRITY_FAIL`、`NEGATIVE_CONTROL_INCONCLUSIVE`、
`NEGATIVE_CONTROL_FAIL` 和 `NEGATIVE_CONTROL_PASS`。

Main Go 条件全部满足：

1. integrity 与 readiness 通过；
2. 条件模型 HABS 相对论文 ECDF 改善至少 5%；
3. hierarchical bootstrap 95% CI 下界大于 0；
4. calibration error 最多相对恶化 10%；
5. permutation calibration 可用；
6. 单侧 permutation p 值不超过 0.05；
7. null model-selection rate 不超过 6%。

candidate headroom 已移出硬 gate。Main 状态分为 `INTEGRITY_FAIL`、
`DATA_NOT_READY`、`NO_GO` 和 `GO`。

## 11. 解释边界

E1 Go 只说明 SWE-Bench 已观察仓库的未来任务中，静态任务属性含有工具名之外的
复用间隔预测信息。它无法直接说明条件 TTL 会提升论文效用、降低 KV occupancy 或
缩短 JCT。E2 和 E4 必须继续使用公平候选 TTL 与闭环调度实验验证这些结论。
