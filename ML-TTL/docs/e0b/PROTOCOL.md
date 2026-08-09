# E0b：任务属性清晰度与 TTL 决策收益扫描

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-07-28
- Verification Status: SPECIFIED
- Version Label: e0b_protocol_v1
- Main Config: `../../experiments/e0b/configs/main.json`
- Smoke Config: `../../experiments/e0b/configs/smoke.json`

## 1. 目标

E0b 回答一个受控问题：同一工具内的任务属性需要多清晰、条件时延分布需要分离到
什么程度，条件生存模型才能在测试集上稳定提高 Continuum 的论文效用。

E0a 已提供存在性证据：条件模型相对 per-tool ECDF 提高
`35.70 ms/event`，属性打乱后差值为 `-0.039 ms/event`。E0b 将该单点扩展为
属性噪声与分布分离度的响应面，并在同一 anchor 上扫描 CV、训练样本量和 benefit。

## 2. 预注册问题

主问题：对给定分布分离比 (r)，带噪任务属性能够容忍的最大翻转概率
(p^*(r)) 是多少？

辅助问题：

1. 增益是否随分布分离增强而总体上升？
2. 增益是否随属性噪声增加而总体下降？
3. 结论在较高 duration CV、论文 (K=100) 附近和不同 benefit 下是否成立？
4. 条件模型能够捕获多少仅凭观测属性可实现的 oracle headroom？

## 3. 数据生成

### 3.1 潜变量与观测属性

所有事件共享工具名 `database_query`。潜在 regime 为 `fast` 和 `slow`，概率均为
0.5。该 balanced 设置保持两类样本权重相同。

模型看到的属性是 `large_payload`。对于每个事件，以概率 (p) 对真实 regime 标签
执行对称翻转。主网格使用：

```text
p = [0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]
```

属性准确率为 (1-p)。在 balanced binary 条件下，其互信息为
(1-H_2(p)) bit；`p=0.5` 表示属性不含 regime 信息。

### 3.2 Duration 分布

两个 regime 都使用 lognormal duration，并共享同一 CV。主网格固定 CV=0.5。
总体算术平均 duration 固定为 150 ms，以隔离条件分离带来的价值。给定 slow/fast
均值比 (r)：

\[
m_{fast}=\frac{2\times150}{1+r},\qquad
m_{slow}=r\,m_{fast}.
\]

主网格为：

```text
r = [1, 1.5, 2, 4, 8]
```

对应均值如下：

| Ratio | Fast mean | Slow mean | Overall arithmetic mean |
|---:|---:|---:|---:|
| 1.0 | 150.00 ms | 150.00 ms | 150.00 ms |
| 1.5 | 120.00 ms | 180.00 ms | 150.00 ms |
| 2.0 | 100.00 ms | 200.00 ms | 150.00 ms |
| 4.0 | 60.00 ms | 240.00 ms | 150.00 ms |
| 8.0 | 33.33 ms | 266.67 ms | 150.00 ms |

Lognormal 参数必须由指定算术均值和 CV 唯一计算：

\[
\sigma^2=\log(1+CV^2),\qquad
\mu=\log(m)-\frac{\sigma^2}{2}.
\]

### 3.3 划分与随机性

主实验对每个 cell 使用 20 个 seeds。每个 seed 独立生成 2,000 个训练事件、500 个
验证事件和 10,000 个测试事件。三个 split 使用独立 RNG stream。

train、validation 和 test 使用由 seed 与 split 名称确定的独立随机流。同一
cell/seed 内，ECDF、条件模型和 oracle 共享完全相同的 duration、潜变量、观测属性
和测试事件。结果保存输入 duration hash 和候选 TTL hash，用于验证配对。

## 4. 实验矩阵

### 4.1 主响应面

`attribute_noise × distribution_ratio` 形成 7×5=35 个 cells。固定项为：

- duration CV=0.5；
- train=2,000；
- validation=500；
- test=10,000；
- benefit=200 ms；
- balanced latent regime；
- 总体算术平均 duration=150 ms。

`ratio=1` 检验“属性与 duration 无关”的分布负对照；`noise=0.5` 检验“观测属性
不含信息”的特征负对照。

### 4.2 Anchor 与单因素扫描

Anchor 为：

```text
noise=0.25, ratio=4, CV=0.5, train=2000, benefit=200 ms
```

围绕 anchor，每次只修改一个因素：

- CV：`[0.25, 0.5, 1.0, 2.0]`；
- train：`[20, 50, 100, 500, 2000]`；
- benefit：`[50, 100, 200, 400]` ms。

Anchor 在各扫描和主网格中只执行一次。去重后，main 配置包含 45 个参数 cells。

Smoke 配置缩小网格、seed 和样本量，只验证场景生成、配对、指标和输出 schema。
Smoke 结果不参与科学判定。

## 5. 固定对比条件

### 5.1 方法

Baseline 是论文 per-tool ECDF，只能看到工具名。所有事件工具名相同，因此 baseline
对一个 cell 内的全部事件选择同一个 TTL。

条件模型沿用 E0a 的 validated depth-one empirical survival tree。它可以按观测属性
`large_payload` 分成两个叶节点，每个叶节点使用自己的训练 ECDF。只有验证集上的
论文效用增量超过 2 ms/event 时才启用分裂。

### 5.2 共享候选集与效用

两种方法共享候选 TTL：

\[
\mathcal A=\{0\}\cup\{\min(d,1000):d\in D_{train}\}.
\]

候选值相同时只保留一个。效用严格保持论文形式：

\[
u(d,\tau)=B\,\mathbf 1[d\le\tau]-\tau.
\]

主网格使用 (B=200) ms。出现相同期望效用时选择更短 TTL。两种方法使用相同训练、
验证和测试事件，不允许为任一方法单独调整候选集、benefit 或 tie-break。

## 6. Oracle Headroom

E0b 报告两个解析 oracle：

1. `observed_attribute_oracle` 只看到带噪属性，并使用由噪声率和两个 lognormal
   分布确定的真实条件 CDF；
2. `latent_regime_oracle` 看到未翻转的真实 regime。

主要 headroom 定义为 observed-attribute oracle 相对 per-tool ECDF 的效用差。条件模型
捕获率为：

\[
\frac{U_{ML}-U_{ECDF}}
{U_{oracle(x)}-U_{ECDF}}.
\]

分母低于 5 ms/event 时仅报告绝对效用与 regret，不报告稳定的比例结论。
两个 oracle 的差值量化属性噪声造成的不可恢复损失。

## 7. 指标

主指标是测试事件上的配对平均效用差：

```text
ML gain = mean(ML utility - ECDF utility), ms/event
```

每个 cell 还需报告：

- ECDF、ML 和两个 oracle 的平均效用；
- observed-oracle headroom 与 headroom capture fraction；
- ECDF/ML decision regret；
- ECDF/ML Brier score；
- hit rate；
- ECDF TTL、ML fast TTL、ML slow TTL；
- 正收益 seed 比例；
- 相邻网格方向一致率。

Brier horizons 在 main 配置中固定为
`[25, 50, 75, 100, 150, 200, 400, 800]` ms。

主输出至少包含两张响应面：`ML gain` 与 `headroom capture`。同时输出每个 ratio 的
(p^*(r))，即仍满足实际收益门槛的最大属性噪声，并换算为属性准确率和互信息。

## 8. 统计方法

- 置信水平：95%；
- bootstrap：10,000 次；
- main bootstrap seed：20260728；
- 配对 seed 级非参数 bootstrap：对每个 seed 的配对平均效用差重采样；
- 主网格用于估计响应面，科学判定只使用预注册门槛，不追加逐 cell 显著性检验；
- 单因素扫描报告同时置信带；
- 所有效用差、Brier 差和 action 差均在相同测试事件上配对。

不得把单个 seed 内的 10,000 个事件视为 10,000 个独立实验重复。seed 是生成过程的
独立重复单位，置信区间反映不同生成 seed 之间的效用差波动。

## 9. Go / No-Go

Main 只有在下列条件全部满足时通过：

1. `ratio=1` cells 的绝对增益小于 2 ms/event，95% CI 包含 0；
2. `noise=0.5` cells 的绝对增益小于 2 ms/event，95% CI 包含 0；
3. `noise=0.25, ratio=4` 的增益 CI 下界大于 10 ms/event；
4. 该 target cell 捕获至少 40% observed-oracle headroom；
5. 该 target cell 至少 90% seeds 为正收益；
6. ratio=4 时，最大通过噪声 (p^*\ge0.25)；
7. train=100 时增益 CI 下界大于 0，headroom capture 至少 20%；
8. CV=1.0 时增益 CI 下界大于 0；
9. 至少 80% 的相邻比较符合“分离增强时收益不降、噪声增加时收益不升”；
10. Brier 与效用改善方向一致；
11. 输入 hash、候选 hash、场景数和所有指标通过完整性检查。

任一要求失败即为 No-Go。No-Go 需要保留完整响应面，并按以下顺序解释：

1. oracle headroom 是否存在；
2. 条件模型是否捕获 headroom；
3. 验证集分裂门槛是否过度保守；
4. 小样本、较高 CV 或属性噪声是否导致校准失败；
5. 预测改善是否没有改变最优 TTL。

## 10. Claim Boundary

E0b 的通过结论限定为：在 balanced binary、lognormal、无删失的合成环境中，带噪
决策时属性达到预注册清晰度后，条件生存模型能够在共享候选 TTL 和论文效用下提高
测试效用。

E0b 不支持以下结论：

- 真实 agent trace 中存在同等强度的条件信息；
- 条件模型能够降低 GPU KV 驻留成本；
- 条件模型能够改善 scheduler throughput、JCT 或尾延迟；
- 条件模型能够处理自然 prefix retention、capacity competition 或 forced release；
- 条件模型在 native CPU offload 下具有边际收益；
- binary attribute 的阈值可以直接外推到连续、高维或缺失特征。

通过 E0b 后，下一证据层需要在 program-level chronological real trace 上复验条件信息、
校准、TTL regret 和属性噪声边界。
