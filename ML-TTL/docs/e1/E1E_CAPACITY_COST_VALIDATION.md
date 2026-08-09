# E1e Agent Continuation Cache 容量机会成本验证

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-30
- Verification Status: VERIFIED
- Version Label: e1e_capacity_cost_validation_v1
- Source: `results/e1e/e1e_20260730_qwen3_8b_single_4090_lru_smoke_v1`
- Overall Confidence: MECHANISM EVIDENCE

## 验证结论

冻结的 E1e smoke 在一张 RTX 4090、本地 Qwen3-8B 和 256-block 人工 KV 容量上
完成，7 项机制门控全部通过。24 个独立 trial 呈现预定的三段响应：

| 压力 | Target cached tokens | Victim cached tokens | Target benefit | Victim cost | Net value |
|---|---|---|---:|---:|---:|
| low | 两策略均 1024 | 两策略均 1024 | -0.28 ms | -0.10 ms | -0.18 ms |
| boundary | 优先 1008，旁路 0 | 旁路 0，优先 1008 | 90.83 ms | 91.28 ms | -0.45 ms |
| overload | 两策略均 0 | 两策略均 0 | 0.14 ms | -0.16 ms | 0.30 ms |

低压和过载条件的策略差均低于 0.31 ms。边界压力下，优先对象 TTFT 约 22.8 ms，
旁路对象约 113.9 ms。保护 144 MiB 的 1024-token cache 可获得约 90.83 ms 收益，
同时产生约 91.28 ms victim 重算代价，对应约 646 和 649 ms/GiB。

E1d 独立测得 1024-token cache benefit 为 88.36 ms；E1e target benefit 高 2.80%。
两种请求构造、容量设置和运行日期下的结果方向及量级一致。

## 对主线的推进

结果显示 GPU 压力成本具有明显的状态依赖：

- 低压时，延长 residency 没有观测到旁路损失；
- 容量边界时，保留一个等长 cache 会把约 91 ms 重算成本转移给另一个 cache；
- 过载时，单次 recency 优先无法维持 residency，保护收益接近零。

因此，Stage-A 的统一 pressure multiplier 无法表达实际机会成本。后续决策目标需要
比较同一容量竞争集合内的相对价值密度：

```text
value_i(tau) = P(T_i <= tau | x_i, workflow, load)
               * B(prefix_tokens_i)
               - displaced_value_i(tau, pressure)
```

等长、等复用概率对象的净值应接近零；ML 的潜在收益来自正确识别不同 next-arrival
概率、prefix benefit 或共享 fanout 的对象，并将有限容量分配给较高价值对象。

## 运行时限制

本轮执行环境 `/home/data/25_oyzx/continuum/vllm-continuum` 不包含 current-vLLM 实验
使用的 TTL-protected block-pool API，因此通过 LRU recency 实施可控的 residency
priority，只验证容量竞争和机会成本。

复核后确认物理实现仍保存在 `/home/data/25_oyzx/Agentrix/vllm`，其虚拟环境、
`get_ttl_retention_snapshot()`、TTL protection 注册、protected-candidate skip 和 forced
eviction 代码均存在。`offload/compat/current/run_continuum_reproduction.sh` 默认使用该
解释器。此前“旧 Agentrix vLLM 工作树已不在本地”的记录源于检查了错误路径
`/home/data/25_oyzx/cagent-work/Agentrix/vllm`，现予更正。下一轮物理 TTL scheduler A/B
可以直接使用正确工作树，无需重新实现 block-pool API。

归档 result 的 claim-boundary 文本写有 `removed current-vLLM TTL pin runtime`。该措辞
应解释为“本轮所选 runtime 未加载物理 pin”，不表示实现文件已从机器删除。数值结果、
缓存干预和门控计算不受此路径更正影响。

## 统计与复现检查

- 每个 pressure/probe 有 2 个 ABBA 配对，所有预期 cached-token 状态逐项满足；
- boundary 的两个 target effect 为 91.00、90.67 ms；
- boundary 的两个 victim effect 为 91.40、91.16 ms；
- 结果 bundle 的 7 个内容文件和运行源文件 SHA-256 全部复核通过；
- 项目完整单元测试为 147 passed。

两个配对只支持 mechanism smoke，区间估计和跨时段稳定性仍需更多重复与独立 engine
lifecycle。当前结果不支持端到端 JCT、吞吐量或 ML-TTL 性能结论。

## Fallacy Scan

- Coverage: 11/11 checked

| 类型 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | CAUTION | 单模型、单对象长度可能掩盖不同长度和负载的交互。 |
| Ecological fallacy | NOTE | 请求级机会成本不直接等于 workflow JCT。 |
| Berkson's paradox | NOTE | 压力点由冻结容量算术确定。 |
| Collider bias | NOTE | 没有按复用成功或任务成功事后筛选。 |
| Base-rate neglect | CAUTION | 本轮固定发生 probe，尚未乘入真实 next-arrival 概率。 |
| Regression to the mean | NOTE | ABBA 和完整样本保留降低极端值复测风险。 |
| Survivorship bias | CAUTION | 不包含 terminal、cancel、timeout continuation。 |
| Look-elsewhere effect | NOTE | 三个压力点和门控在运行前冻结。 |
| Garden of forking paths | CAUTION | E1e 设计使用了 E1d 的 1024-token 结果，属于开发链。 |
| Correlation != causation | NOTE | cache recency 是受控干预，可解释局部 displacement effect。 |
| Reverse causality | NOTE | residency priority 在 probe 到达前设置。 |

## 下一门控

下一开发实验使用不等价值对象，固定总容量并扫描：

1. prefix 长度和实测 `B(prefix)`；
2. continuation 到达概率与 gap 分布；
3. shared-prefix fanout；
4. LRU、benefit-only、probability-only、oracle value-density 策略。

只有 oracle value-density 相对 LRU 具有稳定净收益，且可观测特征能够缩小 oracle
regret，才进入 `/home/data/25_oyzx/Agentrix/vllm` 的物理 TTL scheduler A/B。
