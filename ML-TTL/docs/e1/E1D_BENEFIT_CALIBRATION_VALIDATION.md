# E1d Agent Continuation Cache 收益标定验证

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run + validate
- Origin Date: 2026-07-29
- Verification Status: VERIFIED
- Version Label: e1d_benefit_calibration_validation_v1
- Source: `results/e1d/e1d_20260729_qwen3_8b_single_4090_development_v1`
- Overall Confidence: DEVELOPMENT EVIDENCE

## 结果

冻结开发配置在一张 RTX 4090、本地 Qwen3-8B、BF16 eager 和 Continuum vLLM
`0.1.dev9+g316a58794` 上完成。48 个冷/热配对全部获得正 TTFT 节省；cold 条件均为
0 cached tokens，hit 条件在六个长度上均命中完整目标 prefix。四项开发门控全部通过。

| Prefix tokens | 理论 KV | Cold TTFT | Hit TTFT | 节省中位数 | 配对 bootstrap 95% CI |
|---:|---:|---:|---:|---:|---:|
| 128 | 18 MiB | 25.94 ms | 20.86 ms | 5.18 ms | [4.97, 5.21] |
| 256 | 36 MiB | 40.33 ms | 20.86 ms | 19.47 ms | [19.33, 19.57] |
| 512 | 72 MiB | 60.36 ms | 21.12 ms | 39.23 ms | [38.97, 39.54] |
| 1024 | 144 MiB | 110.28 ms | 21.84 ms | 88.36 ms | [87.97, 88.75] |
| 2048 | 288 MiB | 208.52 ms | 23.14 ms | 185.35 ms | [184.71, 186.70] |
| 4096 | 576 MiB | 424.28 ms | 25.62 ms | 398.83 ms | [397.35, 402.02] |

AB 与 BA 的平均节省差在 128--1024 tokens 上不超过 0.22 ms，在 2048 和 4096
tokens 上分别为 1.44 和 2.94 ms，所有顺序下方向一致。运行耗时 34.48 秒；engine
启动日志报告该配置具有 25,536-token GPU KV 容量。

## 对主线的含义

Stage-A 的 `B=1000 ms` 高于这次测得的完整范围。以本地硬件实测替换任意 benefit 后，
TTL 策略可获得的单次 continuation 上限约为 5--399 ms，并随 prefix 长度稳定增加。
这解释了旧离线 utility 对 `B` 高度敏感的部分原因，也提供了训练标签之外的系统侧
价值特征：prefix tokens、KV bytes 和局部重算收益。

该结果支持继续研究 ML-TTL，但后续目标应使用条件期望净价值：

```text
P(next continuation arrives before tau | task, workflow, load)
  * measured_recompute_benefit(prefix_tokens)
  - measured_capacity_opportunity_cost(KV_bytes, tau, pressure)
```

当前证据尚未证明 ML 相对强 ECDF 改善工作流完成时间。它完成了 benefit 标定，并将
下一处不确定性定位到 GPU 压力的机会成本和真实 next-arrival 概率。

## 统计与复现检查

- 48/48 配对为正，六个长度的中位数随 prefix 单调增加；
- bootstrap 以同一 engine 生命周期内的 8 个请求对为单位，只描述运行内抖动；
- ABBA 控制短时漂移，但没有跨进程、跨时段和跨 workload 随机效应；
- 结果 bundle 中 5 个原始产物的 SHA-256 全部复核通过；
- 运行源文件和冻结配置另存于 `hashes/source_manifest.json`；
- 项目完整单元测试为 143 passed。

## Fallacy Scan

- Coverage: 11/11 checked

| 类型 | 状态 | 说明 |
|---|---|---|
| Simpson's paradox | CAUTION | 只测一个 engine 和单并发，聚合曲线不能覆盖不同负载分层。 |
| Ecological fallacy | NOTE | 结论单位为请求对，不外推到完整 agent workflow。 |
| Berkson's paradox | NOTE | prefix 长度由受控网格选择，未按成功请求事后筛选。 |
| Collider bias | NOTE | 当前没有按 next-arrival 或任务成功条件化。 |
| Base-rate neglect | CAUTION | 只测已到达 continuation 的收益，复用到达概率仍待建模。 |
| Regression to the mean | NOTE | ABBA 与固定网格降低了按极端样本复测的风险。 |
| Survivorship bias | CAUTION | 不包含 terminal、cancel 和 timeout workflow。 |
| Look-elsewhere effect | CAUTION | 长度网格在 smoke 后冻结，属于开发选择。 |
| Garden of forking paths | CAUTION | smoke 结果参与开发配置设计，已在冻结记录披露。 |
| Correlation != causation | NOTE | cold/hit 为受控干预，可解释局部 cache benefit；JCT 因果效应尚未测量。 |
| Reverse causality | NOTE | cache 条件在 continuation 执行前设置。 |

## 下一门控

下一轮使用 `num_gpu_blocks_override` 构造低、中、高三档容量压力，在相同请求序列下比较
无保护与固定 TTL 保护。需要记录 victim continuation 的 cached tokens、TTFT/JCT、
forced eviction、pinned block-ms，并由被驱逐 victim 的额外重算时间估计
`capacity opportunity cost`。先跑单 seed mechanism smoke；只有出现可重复的受保护收益
与旁路损失，才进入多 seed 压力曲线。
