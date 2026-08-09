# E1e Agent Continuation Cache 容量机会成本协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-30
- Verification Status: FROZEN BEFORE SMOKE
- Version Label: e1e_capacity_cost_protocol_v1

## 研究目标

E1d 已测得 1024-token continuation cache 命中可节省约 88 ms TTFT。E1e 测量在容量
边界上优先保留该 cache 时，被挤压的等长 victim 需要承担多少额外重算延迟。该值是
后续 TTL utility 中 capacity opportunity cost 的第一个实测锚点。

## 干预设计

本轮沿用 E1d 的 `/home/data/25_oyzx/continuum/vllm-continuum` 环境，该环境未包含
current-vLLM 的物理 TTL pin block-pool 修改。物理实现仍保存在独立工作树
`/home/data/25_oyzx/Agentrix/vllm`。本轮使用 prefix-cache LRU recency 作为受控
residency-priority proxy：

1. 清空 cache，依次加载 1024-token target 和 victim；
2. 再访问 target 或 victim，使选中对象位于 LRU 新端；
3. 注入若干互不共享的 1024-token pressure prefixes；
4. 单独 probe target 或 victim，记录 `num_cached_tokens` 和 TTFT；
5. 每个 probe 使用独立 trial，避免 probe 之间互相改变 cache；
6. 两种保护顺序按 ABBA 轮换。

GPU KV 容量固定为 256 blocks，即 4096 tokens。每个对象占 64 blocks：

| 压力 | Pressure prefixes | 总 footprint | 预期 |
|---|---:|---:|---|
| low | 1 | 192 blocks | target、victim 均命中 |
| boundary | 3 | 320 blocks | 只保留 recency 优先对象 |
| overload | 5 | 448 blocks | target、victim 均被驱逐 |

## 指标与门控

- target benefit：保护 victim 时的 target TTFT 减去保护 target 时的 target TTFT；
- victim cost：保护 target 时的 victim TTFT 减去保护 victim 时的 victim TTFT；
- net value：target benefit 减去 victim cost；
- boundary 的 target benefit 和 victim cost 中位数均至少 40 ms；
- low 两对象均命中至少 90%，boundary 只命中选中对象，overload 两对象均为 0 命中；
- 等长对象的 boundary `|net value| <= 20 ms`。

Smoke 通过只支持 LRU 容量边界机制和对称机会成本。它不验证 TTL pin，也不支持
并发 JCT、吞吐量或 ML-TTL 性能主张。

## 执行命令

```bash
/home/data/25_oyzx/continuum/continuum/bin/python \
  experiments/e1e/run.py \
  --config experiments/e1e/configs/smoke_single_4090_v1.json
```

预检通过后增加 `--execute`。
