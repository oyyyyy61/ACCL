# E1d Agent Continuation Cache 收益标定协议

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-29
- Verification Status: PLANNED
- Version Label: e1d_benefit_calibration_protocol_v1

## 目标

Stage-A 使用的 `B=200..5000 ms` 属于敏感性参数。E1d 在同一张 RTX 4090 和本地
Qwen3-8B 上测量 agent continuation cache 命中相对完整重算实际节省的首 token 时间，
并计算理论 KV 字节占用。该结果用于约束后续 TTL utility 的 benefit 输入。

## 测量对象

一次 parent agent 请求生成固定数量 token，随后工具结果追加到该历史，形成 continuation
请求。每个测量对包含：

- `cold`：清空 prefix cache 后直接提交完整 continuation；
- `hit`：清空 cache，先执行 parent，再提交相同 continuation；
- continuation 固定 `max_tokens=1`，首个输出时间记为近似 TTFT；
- vLLM `RequestOutput.num_cached_tokens` 验证冷条件确实未命中、热条件确实复用。

同一 prefix 长度内使用 ABBA 顺序轮换。每个条件前调用并等待
`reset_prefix_cache()`，模型首用和 kernel 首用由单独 warmup 请求承担。

## Smoke 冻结项

- prefix tokens: 256、1024；
- 每个长度 2 个配对重复；
- parent output 8 tokens，tool result 24 tokens，continuation output 1 token；
- BF16、eager、prefix caching、单 engine、单并发；
- mechanism gate：cold cached tokens 为 0；各长度热命中中位数至少 128 tokens；
  至少 50% 配对的 TTFT 节省为正。

## 结果解释

Smoke 通过只说明计量链路有效。稳定 benefit 曲线需要新 run ID 下增加重复次数和
prefix 长度，并报告配对 bootstrap 区间。并发压力、CPU offload、TTL 驻留策略和
工作流完成时间留给后续实验；当前结果不得直接宣称 ML-TTL 改善 JCT 或吞吐量。

## Smoke 后开发曲线

Smoke 通过后冻结 `development_single_4090_v1.json`：prefix 为 128、256、512、1024、
2048、4096 tokens，每点 8 个 ABBA 配对，按配对中位数执行 2000 次 bootstrap。
开发门控要求 cold 无命中、热命中中位数至少覆盖目标 prefix 的 90%、至少 75% 配对
节省 TTFT，并且相邻长度中至少 80% 呈收益递增。该曲线可以替换 Stage-A 中任意指定的
`B` 做开发诊断；它尚未给出 GPU 压力 shadow price。

## 执行命令

只读预检：

```bash
/home/data/25_oyzx/continuum/continuum/bin/python \
  experiments/e1d/calibrate.py \
  --config experiments/e1d/configs/smoke_single_4090.json
```

GPU smoke：

```bash
/home/data/25_oyzx/continuum/continuum/bin/python \
  experiments/e1d/calibrate.py \
  --config experiments/e1d/configs/smoke_single_4090.json \
  --execute
```

开发曲线：

```bash
/home/data/25_oyzx/continuum/continuum/bin/python \
  experiments/e1d/calibrate.py \
  --config experiments/e1d/configs/development_single_4090_v1.json \
  --execute
```
