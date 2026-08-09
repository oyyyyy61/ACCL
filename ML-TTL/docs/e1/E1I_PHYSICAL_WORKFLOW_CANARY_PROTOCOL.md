# E1i-0 多 Agent 物理 TTL Canary 协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-30
- Verification Status: FROZEN BEFORE GPU CANARY
- Version Label: e1i_physical_workflow_canary_protocol_v1

## 目标

E1h 在分析容量模型中观察到 conditional-value 相对 probability-only 的明确收益，同时
相对 `per-tool ECDF + object value` 的增量置信区间跨零。E1i-0 在 current-vLLM 上检查
进入性能 pilot 前的必要机制：三 Agent cache 能否按照两项冻结策略注册不同的物理 TTL
保护集合，在 GPU KV 压力下保留所选对象，并在真实本地 search 分支回归后复用。

## 冻结范围

从 E1h 选择 6 个 workflow 模板，覆盖 join、screen、race，包含 3 个策略选择分歧模板
和 3 个选择相同模板。每个模板运行 LRU、per-tool value、conditional-value 三项策略，
采用三种循环顺序，共 18 个物理 workflow trials。

每轮流程为：并发加载三个 parent prefix、并发执行原 E1h 文件子集上的真实 `rg`、注入
223 blocks 的背景压力、根据实时 join/screen/race 结果发出 continuation。engine 配置
256 blocks，其中 1 个 null block；策略预算固定为 128 blocks。

E1h 中任何正 TTL 在 canary 中映射为 60 s 物理 lease，原始 10--40 ms TTL 保留在
decision metadata。该映射只检查动作执行和 residency，避免背景压力请求耗时提前终止
保护。CPU offload 关闭。

## 门控

全部条件通过后进入 E1i-1 低成本 pilot：

1. 18 个 trials、6 个模板、3 个 selection-divergent 模板完整；
2. 本地工具 match counts 与 E1h raw events 完全一致；
3. LRU 注册 0 blocks，两项 value policy 注册 blocks 与冻结选择精确一致；
4. 两项 value policy 均产生 protected-candidate skip；
5. 被选择且实际 continuation 的对象至少 90% 命中，并报告 pinned + reused；
6. 未选择且实际 continuation 的对象至少 80% 接近全 miss；
7. forced 和 expired protected blocks 为 0，最终 active protections 为 0；
8. 全程关闭 CPU offload。

## Claim Boundary

模板经过机制覆盖选择，60 s TTL 和压力请求均属 canary 干预。结果只支持物理动作、
residency 和 telemetry 正确性，不支持 JCT、吞吐量或 ML 优于强基线的性能结论。

## 执行命令

```bash
PYTHONPATH=/home/data/25_oyzx/cagent-work \
  /home/data/25_oyzx/Agentrix/vllm/.venv/bin/python \
  experiments/e1i/run.py \
  --config experiments/e1i/configs/physical_canary_single_4090_v1.json \
  --execute
```
