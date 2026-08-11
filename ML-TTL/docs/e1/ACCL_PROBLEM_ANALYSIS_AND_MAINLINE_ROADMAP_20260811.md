# ACCL 文献综合、问题定位与论文主线推进路线

## Material Passport

- Origin Skill: academic-research-suite / deep-research + experiment-agent
- Origin Stage: research synthesis and experiment-to-paper planning
- Origin Date: 2026-08-11
- Version Label: mainline_problem_analysis_roadmap_v1
- Verification Status: EVIDENCE-SYNTHESIZED
- Evidence Boundary: 已完成的 P4aa/P4ab/P4ad/P4ae、DeepResearchBench
  D1/D2/H1/H2/L1/M1，以及截至 2026-08-11 可检索的论文、官方文档和作者代码预览
- Claim Boundary: 所有 Continuum 既有实验均使用本地论文复现；未使用作者实现生成现有结果

## 1. 执行摘要

ACCL 的论文主问题应固定为：在真实 GPU KV 压力下，系统能否利用在线 workflow
criticality，付出有界的非关键路径重算，保护高价值 continuation KV，并相对 fixed
retention、披露清楚的 Continuum 论文复现和 vLLM 等价控制，降低 failure-inclusive
mean/P95 JCT，同时提高 throughput 与 SLO goodput。

现有工作已经完成三类有价值的积累：

1. **组件正确性**：ACCL 能观测压力、执行 lease victim 选择、释放物理 KV block，并记录
   admission、victim、重算和 GPU telemetry；P4ad E2 还观察到了容量匹配条件下由
   criticality 引起的 victim tuple 差异。
2. **限定场景系统收益**：P4aa 中，ACCL 相对 Fixed 和 Continuum-topology 的 throughput
   分别提高 27.19% 和 24.91%，SLO goodput 分别提高 58.28% 和 29.54%；这四个配对区间
   均支持有利方向。mean/P95 JCT 点估计有利，当前区间仍跨 0。
3. **关键边界定位**：P4ab/P4ae、DeepResearchBench H1/H2 和 M1 共同表明，减少保留量、
   admission wait 或 TTFT 后，额外重算、TPOT、batching 和 GPU service cost 仍可能抵消
   端到端收益。当前主要研究缺口位于 lease 价值变化与系统服务率之间的转换链路。

目前可以明确的结论是：selector ranking 已通过充分的组件诊断，继续调整 score 的预期收益
很低；“过期 lease 长期占用 KV”仍是一项待验证假设。M1 操作的是未来消费者确定、仅到达较晚
的 live lease，因此其负结果不能证明真正 stale/dead lease 不值得释放，也不能证明 stale
lease 已经构成当前主要瓶颈。

下一步先利用已有 trace 完成 consumer-set/value census 和离线 realized-future
counterfactual。只有当离线分析发现足量的 stale 或低边际价值 lease，并显示正向总 action
utility 时，才实现 lifecycle/value 更新并运行一次 AB/BA GPU 开发实验。若该 exposure 很少，
研究工作直接转向外部基线补全、真实 branching workload 扩展和 service-rate 解释，停止继续
生成 lifecycle 版本。

## 2. 论文主线与评价口径

### 2.1 核心机制

在 KV 容量不足时，ACCL 对候选 lease 的未来价值进行在线估计，优先释放未来复用概率低、
距离复用较远、对 workflow 关键进展影响小且重算成本可控的 KV；释放获得的物理 block 用于
推进 admission 或其他关键任务。系统允许增加一部分非关键路径计算，只要端到端收益覆盖该
成本并保持在资源预算内。

完整的动作效用应写为：

```text
ActionUtility(S, t)
  = admission / queueing / critical-progress benefit
  - expected critical-path recomputation and return-queue latency
  - release / bookkeeping overhead
  - added GPU service cost
```

其中 `S` 是一次释放的 lease 集合。使用集合级效用有两个原因：物理 KV block 可能因共享前缀
而重叠，admission benefit 也常在释放量跨过 deficit 阈值后才出现。

### 2.2 主指标与机制指标

论文主指标保持以下顺序：

| 层级 | 指标 | 用途 |
|---|---|---|
| Primary | failure-inclusive mean JCT | 反映完成、失败和超时的总体 workflow 成本 |
| Primary | failure-inclusive P95 JCT | 反映尾部体验和关键路径延迟 |
| Primary | throughput | 衡量单位时间完成的 workflow 数量 |
| Primary | SLO goodput | 衡量单位时间满足 JCT SLO 的 workflow 数量 |
| Integrity | completed/submitted、failure taxonomy | 防止只在成功请求上报告延迟 |
| Mechanism | admission wait、actual victim、reclaimed blocks | 验证释放是否改变 admission |
| Mechanism | critical/off-critical computed tokens | 定位计算成本落在哪类路径 |
| Mechanism | retained block-ms、hit/miss、recompute | 描述 KV 生命周期和复用结果 |
| Service | TTFT、TPOT、active sequences、batch occupancy | 解释 admission 收益如何进入服务阶段 |
| Cost | GPU utilization、GPU-seconds/workflow、energy | 判断收益是否由不可接受的计算放大换取 |

computed tokens 不设单独的方向性硬约束。额外计算可作为机制的一部分；仅当 GPU-hours、能耗
或 compute amplification 超过预先披露的预算，才判定资源代价不可接受。

### 2.3 基线身份

| 名称 | 论文中的准确含义 | 作用 |
|---|---|---|
| Fixed | 项目内部 hard-retention 控制，不执行 policy-selected admission victim release | 隔离主动释放的总体作用 |
| Continuum-topology | 按论文描述实现、使用冻结 topology TTL 的本地复现 | P4aa 的论文型基线 |
| Continuum-adaptive | 按论文描述实现、使用预先校准 request-level adaptive TTL 的本地复现 | 更强的 P4ab/P4ae 基线 |
| leases-off / vLLM-equivalent | 关闭 ACCL lease 机制并保持同一 serving stack 的控制 | 给出基础运行时参考点 |
| capacity-matched blind | 保持 release capacity 和动作机会匹配，移除 criticality 权重 | 识别关键路径感知的因果贡献 |
| ACCL-current frozen v5 | 冻结 ranking 与即时 deficit release budget 的内部策略 | lifecycle 单变量开发对照 |

Fixed、Continuum-topology 和 Continuum-adaptive 均为本项目实现。现有实验不得表述为使用
Continuum 官方源码或与作者系统逐行一致。Continuum 作者现已公开
[vllm-continuum 预览仓库](https://github.com/Hanchenli/vllm-continuum)；其 README 说明当前
预览支持 Continuum-style scheduling，但尚未包含论文中的 estimation。后续可以做兼容性和
语义审计，现有实验的 provenance 保持不变。

## 3. 已完成实验证据综合

### 3.1 P4aa：当前最有利的系统结果

P4aa 包含 3 个 matched order blocks、9 个 fresh-server cells。ACCL 完成 9/9 个 workflow，
Fixed 和 Continuum-topology 各完成 8/9。基线失败均伴随 supervisor fanout contract
violation，因此完成率差异保留在 failure-inclusive 端点中，同时不能全部归因于缓存策略。

| 指标 | ACCL | Fixed | Continuum-topology |
|---|---:|---:|---:|
| Completed / submitted | 9 / 9 | 8 / 9 | 8 / 9 |
| Mean JCT (s) | 69.095 | 69.536 | 69.899 |
| P95 JCT (s) | 82.924 | 86.943 | 84.205 |
| Throughput (workflow/s) | 0.032433 | 0.025500 | 0.025965 |
| 75 s SLO goodput (workflow/s) | 0.025226 | 0.015938 | 0.019474 |

相对 Fixed，ACCL 的 throughput 提高 27.19%，SLO goodput 提高 58.28%；相对
Continuum-topology 分别提高 24.91% 和 29.54%。四个有利区间均排除 0。mean/P95 JCT 的
点估计均有利，区间跨 0 表示当前样本对延迟效应大小仍缺少足够精度，并不否定已经观察到的
点估计或 rate endpoint 证据。

相对 Continuum-topology，ACCL 的 retained block-ms 降低 80.45%、mean TTFT 降低
7.33%、active-sequence occupancy 提高 9.66%；weighted TPOT 增加 4.78%、
GPU-seconds/workflow 增加 3.63%。这些结果初步展示了释放 KV、加快 admission 和提高并发
服务的转换路径，也提示重算与 token service 会吸收一部分 JCT 收益。

### 3.2 P4ab/P4ad：强基线与 victim-identity 诊断

P4ab c512 的 16 个 cells 均完成。ACCL 相对 Continuum-adaptive 的 mean JCT、P95 JCT 和
rate endpoint 变化为 +2.16%、+2.98% 和 -0.41%，区间均跨 0。与此同时，ACCL 的 mean
TTFT 降低 14.30%、all computed prompt tokens 降低 5.07%、eviction-conditioned
recomputation 降低 54.09%，weighted TPOT 增加 4.91%。该组结果说明机制指标改善并不自动
形成稳定端点优势。

P4ad E2 在 victim count、admission flip 和释放容量近似匹配的条件下，观察到 aware 与 blind
选择不同 victim tuple，并且 blind tuple 在 3 个动作中的 critical-path loss weight 均更高。
这是 online criticality 可以改变 victim identity 的组件证据。E3/E4 没有形成可替代 tuple，
因此当前尚缺稳定、重复的 criticality treatment endpoint contrast。

### 3.3 P4ae：五臂确认矩阵给出的边界

P4ae 完成 5 arms、25 cells。ACCL 相对 capacity-matched blind 的 mean JCT 降低 2.77%、
SLO goodput 提高 21.68%，两个 95% 区间均跨 0；相对 Continuum-adaptive 的 mean JCT 高
21.15%、throughput 低 44.74%，不利区间排除 0。

这组结果有两层含义。第一，criticality-aware 方向仍存在有利点估计，但当前 victim contrast
较稀疏，无法支撑宽泛的因果收益主张。第二，adaptive Continuum 在该 workload 和压力下
具有明显优势，说明 TTL、admission、batching 与服务率的联合效果需要进入 ACCL 的解释框架。
P4ae 是正式负向边界，应保留在论文中作为适用范围和设计动机，避免围绕同一矩阵反复调参。

### 3.4 DeepResearchBench：真实 branching workflow 外部有效性

DeepResearchBench D1/D2 完成了真实 workflow 接入、压力形成、协议修复和 telemetry 验证。
D2 的单重复点估计中，ACCL 相对 blind 的 mean/P95 JCT 降低 7.93%/9.98%，总 computed
tokens 增加 4.17%、critical-path recomputation 降低 10.66%。由于 D2 没有运行间区间，
它适合作为开发信号和机制示例。

H1 v2 的 24-task prospective block 中，ACCL 相对 blind 的 mean JCT 高 14.02%、throughput
低 35.21%；相对 adaptive Continuum 的 mean JCT 高 0.25%、throughput 低 15.52%。H2
反转 aware/blind 顺序后，ACCL 相对 blind 的 mean JCT 仍高 5.32%，throughput 转为高
5.26%，SLO goodput 持平。顺序反转降低了对 H1 吞吐差异的置信度，同时保留了 ACCL 的残余
mean-JCT service cost。

H2 的机制遥测进一步定位了转换损失：相对 blind，ACCL retained block-ms 降低 7.38%、
mean admission wait 降低 14.14%、TTFT 降低 5.48%；critical/off-critical recomputation
分别增加 8.09%/27.81%，TPOT 增加 9.64%、GPU-seconds/workflow 增加 6.26%。仅 13/175
个可比动作改变 victim identity，表明 criticality treatment exposure 很稀疏。

### 3.5 L1/M1：开发处理的否决证据

L1 对 optional adaptive headroom 增加了 off-critical、non-confirmed 限制，完成数和吞吐均
下降。该结果说明额外释放的效用依赖候选语义和服务状态，简单增加 release budget 无法保证
系统收益。

M1 保持 frozen v5 ranking 和 release budget，只延迟 supervisor fanout lease 的
`confirmed_pending` promotion。两个 AB/BA blocks 合并后，lifecycle treatment 相对 current
的 mean JCT 高 8.40%、P95 高 10.06%、throughput 低 9.32%、SLO goodput 低 62.83%。
fan-in actual eviction 几乎没有变化，retained block-ms 仅降低 0.93%。

M1 中被处理的 lease 具有确定的未来消费者，只是等待时间较长。该 lease 属于
live-certain-delayed，不能按 stale/dead 处理。M1 已充分否决该项 promotion-delay 设计；
frozen v5 保持内部参考策略。

## 4. 文献检索范围与综合

### 4.1 检索范围

本轮检索覆盖 arXiv、USENIX、PMLR、vLLM 官方文档和作者公开仓库，截止日期为
2026-08-11。关键词围绕 agentic KV cache、workflow criticality、TTL/lease、reuse
prediction、admission control、recomputation、batching 和 tail latency。优先采用论文原文、
会议页面、官方设计文档和作者仓库。该工作属于面向系统设计的检索型综合，不按 PRISMA
系统综述计数；2025--2026 年的部分工作仍是预印本。

### 4.2 核心文献矩阵

| 工作 | 关键思想 | 对 ACCL 的直接启示 |
|---|---|---|
| [Continuum](https://arxiv.org/html/2511.02230v6) | 用工具返回概率、恢复/排队代价和 KV 占用时间联合计算 TTL 价值 | lease 决策需要净价值和 time-to-reuse；criticality 可进入损失权重，但不能形成永久保护 |
| [MARS](https://arxiv.org/html/2604.26963v2) | 联合 admission、scheduling 和 retention，权衡 warm resume 与机会成本 | ACCL 端点收益依赖释放动作能否真正提高服务率，单独优化 victim ranking 不充分 |
| [PBKV](https://arxiv.org/html/2605.06472v1) | 优先处理 retired cache，采用事件驱动更新、多步复用概率与保守预测 | lifecycle 应由 consumer/terminal 事件更新，并区分已终止、仍存活和未来可能复用 |
| [CacheWise](https://arxiv.org/abs/2606.16824) | 用 tool metadata 预测复用，联合 prefix scheduling 与 reuse-aware eviction | workflow/tool 语义可改善 reuse prediction，适合构造 live-uncertain 的动态价值 |
| [KVCache in the Wild](https://www.usenix.org/conference/atc25/presentation/wang-jiahao) | 生产 trace 中 reuse probability 和 reuse time 高度异质，类别层面可预测 | 静态 TTL 难以覆盖分支 workflow；census 应同时统计是否复用与多久复用 |
| [vLLM NIXL KV Cache Lease](https://docs.vllm.ai/en/v0.26.0/design/nixl_kv_cache_lease/) | live consumer 通过 heartbeat 续租，liveness 丢失后到期回收 | consumer liveness 和 value ranking 应分层；失联/终止可直接回收，存活 lease 进入价值判断 |
| [TokenCake](https://arxiv.org/abs/2510.18586) | 根据 agent graph 和运行时状态调度关键任务，并利用工具等待阶段处理 KV | online graph criticality 有系统价值，同时需要与工具等待、调度和内存动作联合设计 |
| [Agentix](https://www.usenix.org/conference/nsdi26/presentation/luo) | 以 agent program/dataflow 为中心进行调度，降低累计等待 | workflow 阶段时间和依赖结构应成为调度与缓存共同输入 |
| [Parrot](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan) | 暴露应用数据流，利用语义变量和依赖进行调度 | ACCL 的差异化基础来自 workflow 级可见性，实验需保留真实 branching/fan-in 结构 |
| [InferCept](https://proceedings.mlr.press/v235/abhyankar24a.html) | 对被工具调用中断的请求选择 preserve、discard 或 swap | 对 waiting continuation 的处理应比较保留、重算和迁移成本 |
| [Concur](https://arxiv.org/abs/2601.22705) | 用 admission feedback 处理并发 agent workload 的中段 thrashing | exact admission flip 和 service feedback 应参与 release budget，而非只依赖即时 deficit |
| [AugServe](https://arxiv.org/abs/2512.04013) | 运行时自适应 scheduling 和 token batching | admission 改善可能被 TPOT/batch occupancy 吸收，需联合报告服务阶段 telemetry |
| [AsymCache](https://arxiv.org/abs/2606.02964) | 考虑位置和 kernel 的实际重算代价，并自适应 chunking | token 数只是计算成本代理，真实重算 latency/GPU cost 更适合进入 utility |
| [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) | chunked prefill 与 stall-free batching 改善延迟和吞吐权衡 | KV 释放后的 prefill 会改变 batching，TPOT 与 batch occupancy 是必要解释变量 |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | 分离 prefill/decode 并围绕 TTFT/TPOT SLO 配置资源 | TTFT 改善与 TPOT 退化可同时出现，workflow JCT 取决于两阶段共同效果 |
| [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) | block-level KV 管理和连续批处理 | leases-off 的同栈控制应纳入论文矩阵，用于量化 ACCL 相对基础 serving 的净价值 |
| [Rental Caching](https://arxiv.org/abs/1208.2724) | 同时考虑对象驻留租金和 miss retrieval cost | retained block-ms 可理解为租金，重算与等待构成 miss cost |
| [GreedyDual-Size](https://pages.cs.wisc.edu/~cao/papers/gd-size/proxy.html) | 将 retrieval cost、对象大小和局部性统一进 cache replacement | lease 价值需要按真实可释放 block 和恢复代价归一化 |
| [Robust Learning-Augmented Caching](https://arxiv.org/abs/2106.14693) | 使用预测提升缓存决策，同时保留最坏情况稳健性 | reuse/value predictor 应配置信心和保守 fallback，减少错误预测对关键路径的伤害 |

### 4.3 综合结论与论文定位

文献形成四点一致认识：

1. **liveness、reuse probability 和 time-to-reuse 是不同变量**。终止任务可立即回收；仍有
   消费者的 lease 需要估计未来价值；已知消费者到达较晚也不等于失效。
2. **缓存价值具有机会成本**。保留 KV 可避免恢复，持续占用也会阻塞 admission、并发和其他
   关键任务，决策应比较完整净效用。
3. **端点由调度和服务共同决定**。TTFT、TPOT、batch occupancy、return queue 和 GPU
   compute 会决定 victim 选择能否转换成 JCT/goodput。
4. **预测需要事件驱动更新和稳健回退**。consumer 生成、分支取消、fan-in 完成、workflow
   终止、真实 cache hit/miss 都应刷新 lease 状态。

ACCL 更稳健的论文定位为：**面向在线 branching workflow，将 critical-path exposure、未来
复用价值、精确物理 deficit/victim subset 和有界非关键路径重算统一到 failure-inclusive
真实 GPU 系统效用中。** 泛化的 critical-aware scheduling 与 MARS/TokenCake 有交集，动态
reuse-aware eviction 与 PBKV/CacheWise 有交集；ACCL 需要依靠上述联合机制及因果消融形成
清晰差异。

## 5. 当前问题定位

### 5.1 已由证据确认的问题

1. **选择到端点的转换链路不稳定。** P4ab、P4ae 和 H1/H2 已多次出现 admission wait 或
   TTFT 改善，同时 TPOT、重算或 GPU-seconds/workflow 增加，最终 JCT/goodput 未改善。
2. **criticality treatment exposure 稀疏。** H2 只有 13/175 个可比动作改变 victim，P4ad
   也只有 E2 获得容量匹配的替代 tuple。大量动作由 dead lease、deficit 或唯一可行集合决定，
   ranking 没有发挥空间。
3. **当前 release budget 只围绕即时 deficit。** 该策略可以完成当前 admission flip，尚未
   显式评估未来 headroom、return queue 或后续 service-rate 收益。
4. **M1 的 lifecycle 目标语义偏差。** 它延迟的是 future consumer 已确定的 live lease，未命中
   consumer-set 归零或 workflow 终止后的 stale exposure；物理 victim 结果也几乎没有变化。
5. **部分运行存在顺序和 workflow 协议混杂。** P4aa 基线失败、D1 tool drift 和 H1/H2 顺序
   反转均已揭示这类影响。failure-inclusive 端点继续保留，论文归因需要区分缓存效果与运行方差。

### 5.2 仍需验证的研究假设

以下内容目前不能作为既定根因：

- 高压阶段是否存在足量 consumer-set 已归零但仍驻留的 dead/stale lease；
- 是否存在 live 但 time-to-use 很长、边际复用价值低且能推动 admission 的 lease；
- 释放这些 lease 能否形成新的 admission flip 或可测量 service headroom；
- 由此增加的重算、return-queue latency 和 batching cost 是否低于端到端收益；
- 当前 workload 是否提供足够多、可重复的 criticality-aware victim contrast。

现有 runtime 已在 join、cancel、error 和 terminal 等事件执行部分释放逻辑，真实 dead leakage
可能有限。因此，先做 trace census 比直接实现新 lifecycle policy 更有判别力。

### 5.3 为什么仍使用 frozen v5 对照

frozen v5 的用途是内部单变量因果控制：ranking、action opportunity 和 release budget 保持
相同，仅改变 lifecycle/value 更新，才能把端点变化归因于该处理。它不承担论文外部基线角色，
也不决定论文最终贡献。

M1 采用 frozen v5 对照符合开发诊断逻辑。后续若持续进行 v5/v6 版本竞赛、围绕内部策略赢负
反复调参，研究中心会重新偏向组件版本。路线中只保留一次 exposure-qualified 内部 AB/BA，
随后回到 Fixed、Continuum、vLLM-equivalent 和 criticality-blind 的论文矩阵。

## 6. 设计修正：两层 lease 模型

### 6.1 第一层：lifecycle / liveness

| 状态 | 定义 | 默认动作 |
|---|---|---|
| DEAD | workflow/producer 已终止、取消或失败，consumer set 为空 | 立即释放，不进入价值排序 |
| LIVE_UNCERTAIN | 分支仍可能产生消费者，复用尚未确定 | 依据条件复用概率、time-to-use 和预测置信度更新价值 |
| LIVE_CERTAIN_DELAYED | 已知未来消费者存在，预计到达较晚 | 比较保留租金与 miss/recompute/return-queue cost |
| IMMINENT_CRITICAL | 消费者即将运行且 miss 会暴露在关键路径 | 赋予较高 miss-loss 权重，同时保留资源预算约束 |

criticality 作为 miss-loss/exposure multiplier 进入效用，避免将 critical lease 处理成永久豁免。
当关键路径阶段完成、slack 增大、分支取消或 consumer 状态变化时，价值随事件更新。

### 6.2 第二层：压力时的集合级边际效用

每次压力动作使用真实 physical marginal blocks 计算候选集合，并显式估计：

- 释放后能否跨过当前或短期 admission deficit；
- 对其他 critical workflow 的 queueing/progress benefit；
- 下一次真实使用的概率和时间；
- miss 后 exposed recomputation、return queue 和 batching 延迟；
- 额外 GPU-seconds、energy 和 bookkeeping overhead；
- 预测置信度与保守 fallback。

离线 oracle 和在线近似均使用同一总效用，避免为 retained block-ms、fan-in hit 或 critical
recompute 分别设置互相冲突的硬方向。只要 failure-inclusive endpoints 与总效用改善，且资源
成本处于预算内，个别机制指标允许出现有界退化。

## 7. 后续执行路线

### 阶段 A：证据与口径冻结，无需 GPU

1. 冻结当前代码、workload、baseline 配置、SLO、failure accounting 和已有结果哈希。
2. 在论文和脚本中统一使用 Fixed、Continuum-topology、Continuum-adaptive、leases-off、
   capacity-matched blind 和 ACCL-current internal control 等名称。
3. 将 P4aa 定位为限定场景支持结果，将 P4ae/H1/H2 定位为转换边界，将 M1 定位为被否决的
   开发消融，停止修改历史解释。
4. 审计 vllm-continuum 预览仓库的 scheduling、TTL、estimation 和 KV API 语义；仅在接口和
   论文语义足够兼容时新增 author-preview arm，并与本地复现分开命名。

### 阶段 B：现有 trace consumer-set/value census，无需 GPU

对每个压力动作和当时每个 resident lease 输出一行结构化记录：

| 字段组 | 必需字段 |
|---|---|
| Identity | run/block、workflow、lease、producer stage、cache block |
| Liveness | consumer set、terminal/cancel/failure、最后一次状态更新时间 |
| Realized future | next actual consumer、time-to-use、最终是否复用、真实 hit/miss |
| Value | critical weight/slack、estimated reuse、recompute latency/GPU cost |
| Pressure | deficit、marginal physical blocks、candidate rank、selected/released |
| Consequence | exact admission flip、return queue、later recompute、stage/JCT contribution |

输出四类 exposure 的数量、retained block-ms、可释放 block、admission flips 和 realized cost。
重点回答：dead lease 能贡献多少真实容量；live-certain-delayed 是否具有正向释放效用；
criticality-aware 候选集合在多少动作上确实存在替代选择。

### 阶段 C：离线 realized-future counterfactual，无需 GPU

在完全相同的 action opportunities 和物理 deficit 上比较：

1. frozen v5 实际集合；
2. 仅修正 liveness 后的集合；
3. 使用 realized next-use/recompute/service cost 的 utility-max 集合；
4. 移除 criticality 权重的 capacity-matched 集合。

主要输出为累计 ActionUtility、可新增 admission flips、critical/off-critical exposed recompute、
GPU service cost、victim identity contrast 和 oracle headroom。报告连续数值与 uncertainty，避免
使用“每个机制指标都必须同向”的进入条件。

决策规则：

- 若 stale/low-value exposure 充足，lifecycle/value 更新获得稳定正向净效用，进入阶段 D；
- 若 exposure 很少或 oracle headroom 接近 0，停止 lifecycle policy 开发，直接进入阶段 E；
- 若 oracle 有收益但在线特征无法区分，先补 reuse/time-to-use predictor，并保留稳健 fallback。

### 阶段 D：一次有判别力的内部 GPU AB/BA

只比较两个处理：

- ACCL-current frozen v5；
- 相同 ranking、相同动作机会和相同 release budget，加入经过阶段 C 验证的 lifecycle/value
  更新。

使用能够自然产生 dead、live-low-value 和 imminent-critical lease 的真实 branching workflow，
执行 AB/BA 顺序平衡和 failure-inclusive accounting。实验目标是验证离线效用能否转化成
admission、JCT/P95、throughput 和 SLO goodput；不再探索额外 selector score 或多组狭窄阈值。

### 阶段 E：论文 GPU 主矩阵

内部处理确认后，使用冻结策略运行：

| 维度 | 建议配置 | 目的 |
|---|---|---|
| Arms | ACCL、Fixed、Continuum-topology、Continuum-adaptive、leases-off/vLLM-equivalent、capacity-matched blind | 覆盖外部效果、基础框架和关键路径因果消融 |
| Workflows | 至少两类真实 branching/fan-in workflow，保留 DeepResearchBench | 验证跨 workflow 重复性 |
| Pressure | low/moderate/high 中选择 2--3 个能产生自然 victim exposure 的水平 | 描述收益区间，避免大量无效容量点 |
| Blocks | matched order blocks，fresh-server 或等价隔离 | 控制运行顺序和残余状态 |
| Endpoints | failure-inclusive mean/P95 JCT、throughput、SLO goodput、completion | 支撑论文主张 |
| Mechanism/cost | victim、admission、recompute、TTFT/TPOT、occupancy、GPU-sec、energy | 解释收益来源和资源代价 |

实验停止条件围绕证据饱和与资源预算设置：每个关键比较获得足够 matched blocks 以估计方向和
区间；连续新增 block 对效应估计影响很小时收束。单个 canary 可在数分钟内验证配置和 exposure，
论文效应需依赖多个独立 matched blocks，不能由一次短运行单独承担。

### 阶段 F：论文写作与主张收束

论文结果组织建议为：

1. **主系统结果**：新冻结矩阵的 failure-inclusive JCT/P95、throughput、goodput 和完成率。
2. **关键路径因果证据**：ACCL 对 capacity-matched blind 的 victim identity、critical
   recomputation 与端点对比。
3. **机制解释**：从 lease 状态、释放容量、admission wait、TTFT/TPOT 到 workflow JCT 的
   完整转换链。
4. **资源权衡**：off-critical recompute、GPU-seconds/workflow、compute amplification 和能耗。
5. **边界与稳健性**：P4ae、H1/H2 的压力/workflow 边界及 order sensitivity。

## 8. 近期可交付清单

| 优先级 | 交付物 | 完成标志 | 是否需要 GPU |
|---:|---|---|---|
| P0 | baseline/provenance 冻结表 | 所有论文图表和脚本名称一致，现有 Continuum 结果明确标注本地复现 | 否 |
| P0 | lease consumer-set census | 每个压力动作可重放，四类 lifecycle exposure 与真实 future reuse 可统计 | 否 |
| P0 | realized-future counterfactual | 给出 frozen v5、liveness-only、utility-max、blind 的连续效用和 headroom | 否 |
| P1 | lifecycle/value 决策 | 依据 exposure/headroom 明确进入一次 AB/BA 或停止该方向 | 否 |
| P1 | internal AB/BA | 仅在 P0 支持时运行，完整记录主端点、机制和成本 | 条件需要 |
| P1 | vLLM-equivalent baseline | 同栈 leases-off 结果进入主矩阵 | 是 |
| P1 | Continuum provenance/preview audit | 本地复现与作者预览的功能差异表；兼容时增加独立 arm | 审计无需，运行条件需要 |
| P1 | 多 workflow、多压力确认 | 至少两类 branching workflow、2--3 个有效压力水平形成 matched estimates | 是 |
| P2 | 论文图表与初稿更新 | 主表、机制图、边界图与 claim-evidence map 对齐 | 否 |

## 9. 论文可用主张层级

当前可直接写入初稿的内容：

- ACCL 提出面向 branching workflow 的 online criticality-aware lease 选择与有界重算机制；
- 系统已经在真实 GPU 上实现 KV 压力观测、物理 victim release 和 failure-inclusive telemetry；
- P4aa 的冻结 workload 上，ACCL 相对两个披露清楚的本地控制获得显著 throughput 和 SLO
  goodput 提升，延迟点估计有利；
- P4ad E2 证明 online criticality 能在容量匹配动作中改变 victim identity；
- P4ab/P4ae 和 H1/H2 揭示从 admission/TTFT 到 service rate 的转换条件，为联合 lifecycle、
  admission 和 compute-cost utility 提供实证动机。

投稿前需要补强的主张：

- 相对 vLLM-equivalent 与强 adaptive Continuum 的跨 workflow 端点优势；
- criticality-aware lease selection 对 JCT/P95/goodput 的重复因果贡献；
- lifecycle/value 更新相对当前策略的净效用，或由 census 证明该方向 exposure 很少；
- 2--3 个真实压力水平上的收益范围、资源成本和适用边界。

该表述允许论文初稿现在开始推进，同时让最终摘要中的宽泛性能数字等待新冻结矩阵。P4aa 负责
提供当前正向系统证据，负向/混合实验负责解释设计演进和适用边界，两类证据共同服务论文主线。

## 10. 本地证据索引

- [`ACCL_RESEARCH_HANDOFF_20260731.md`](./ACCL_RESEARCH_HANDOFF_20260731.md)
- [`P4AA_P4AB_PAPER_RESULTS_20260809.md`](./P4AA_P4AB_PAPER_RESULTS_20260809.md)
- [`P4AA_BASELINE_PROVENANCE_20260807.md`](./P4AA_BASELINE_PROVENANCE_20260807.md)
- [`P4AE_FIVE_ARM_CONFIRMATORY_PROTOCOL_20260809.md`](./P4AE_FIVE_ARM_CONFIRMATORY_PROTOCOL_20260809.md)
- [`DEEPRESEARCHBENCH_ODR_CANARY_RESULTS_20260810.md`](./DEEPRESEARCHBENCH_ODR_CANARY_RESULTS_20260810.md)
- [`DEEPRESEARCHBENCH_ODR_DEPENDENCY_LIFECYCLE_M1_RESULTS_20260811.md`](./DEEPRESEARCHBENCH_ODR_DEPENDENCY_LIFECYCLE_M1_RESULTS_20260811.md)
- [`P4AD_CAPACITY_MATCHED_DIAGNOSIS_20260809.md`](./P4AD_CAPACITY_MATCHED_DIAGNOSIS_20260809.md)
- [`p4ae_five_arm_result_final_v1_20260810.json`](../../results/e1u/p4ae_five_arm_result_final_v1_20260810.json)

## 11. 执行边界

- 不再围绕 v4/v5 的 selector disagreement 扩展实验；它们保留为组件正确性证据。
- 不以 victim 数量、recompute 数量或 computed-token 方向单独判定机制成功。
- 不为进入 GPU 实验设置多个互相独立的零退化条件；使用语义 exposure、总 action utility、
  failure-inclusive endpoints 和资源预算共同决策。
- 不用单次短运行承担论文结论；canary 只负责验证配置、压力和 treatment exposure。
- 不扩大到与主线无关的数据集、调度器或缓存算法；所有新增 arm 都需回答外部基线、因果机制或
  跨 workload 泛化中的至少一个问题。
- 后续最高优先级是验证 lease 价值更新是否具有真实 headroom，并将选择收益稳定转化为
  JCT/P95、throughput 和 SLO goodput。
