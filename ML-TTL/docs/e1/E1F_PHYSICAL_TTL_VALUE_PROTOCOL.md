# E1f Agent Continuation Cache 物理 TTL 价值选择协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-30
- Verification Status: FROZEN BEFORE SMOKE
- Version Label: e1f_physical_ttl_value_protocol_v1

## 研究目标

E1d 给出了 prefix 重算收益曲线，E1e 证明容量边界会产生近似对称的 victim cost。
E1f 使用 `/home/data/25_oyzx/Agentrix/vllm` 中的物理 TTL-protected block pool，检验
有限容量下保护较高期望价值 continuation 是否能够改变实际驻留结果并降低概率加权 TTFT。
本轮不训练 ML，先确认学习策略需要控制的系统动作确实存在正向空间。

## 冻结场景

KV 容量固定为 256 blocks，其中 1 个为 null block，实际可竞争容量为 255 blocks。
parent 按 high、low 顺序加载，因此无保护 LRU 优先驱逐 high。每个 probe 使用独立 trial。

| 场景 | High | Low | Pressure | 设计目的 |
|---|---|---|---:|---|
| probability_signal | 1024 tokens, p=0.80, B=88.36 ms | 1024 tokens, p=0.20, B=88.36 ms | 192 blocks | 隔离 continuation 概率信号 |
| benefit_probability_conflict | 2048 tokens, p=0.35, B=185.35 ms | 512 tokens, p=0.65, B=39.23 ms | 223 blocks | 构造概率排序与期望价值排序冲突 |

第二个场景的总 footprint 为 383 blocks，超出可用容量 128 blocks，恰好等于 high
对象大小。无保护时 high 应完全驱逐；保护 high 时允许驱逐 low 和较早 pressure cache。
由 E1d 锚点计算，high 与 low 的概率加权收益分别约为 64.87 ms 和 25.50 ms。

## 干预与指标

策略为 `lru`、`protect_high`、`protect_low`。保护策略向 parent request 写入 60 s TTL，
后续压力在 TTL 到期前到达。每个场景包含两个 probe、三种策略和两个顺序反转重复，
共 24 个 trial。

主要指标为：

```text
expected_ttft(policy) = p_high * median(TTFT_high | policy)
                      + p_low  * median(TTFT_low  | policy)
gain_vs_lru           = expected_ttft(lru) - expected_ttft(policy)
```

机制证据同时要求 TTL block 注册、protected-candidate skip、selected continuation 的
`reused` 状态、cached-token 命中和零 forced eviction。两个场景均预注册
`protect_high` 为最佳策略；最低期望 TTFT 收益分别为 25 ms 和 20 ms。

## Claim Boundary

本轮的概率是对独立反事实 probe 的合成权重，不代表线上到达抽样。结果只能支持物理
TTL 价值选择机制；并发排队、吞吐量、CPU offload、工作流 JCT、学习模型泛化与漂移
均不在本轮范围。通过后才能合理进入 feature-to-value/TTL 学习与线上工作流回放。

## 执行命令

只读预检：

```bash
PYTHONPATH=/home/data/25_oyzx/cagent-work \
  /home/data/25_oyzx/Agentrix/vllm/.venv/bin/python \
  experiments/e1f/run.py \
  --config experiments/e1f/configs/smoke_single_4090_v1.json
```

GPU smoke 在同一命令末尾增加 `--execute`。
