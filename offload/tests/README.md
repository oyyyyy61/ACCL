# Offload 测试范围

测试按当前保护的代码路径分组。部分文件名保留 `v0`、`v34` 或 `phase8` 等历史标识，
这些名称只说明测试来源，不定义当前项目阶段。

| 组别 | 代表文件 | 保留原因 |
|---|---|---|
| 兼容 manager/sidecar | `test_v0_manager.py`、`test_benchmark_layering.py`、`test_token_mapping.py` | benchmark sidecar 仍使用 manager、allocator 和分层映射 |
| 应用集成 | `test_schema*.py`、`test_estimators.py`、`test_placement.py`、`test_runtime_integration.py` | metadata、placement、lifecycle 和 native 参数合并仍在使用 |
| Component model 正确性 | identity、binding、policy、residency、stale、ready、reclaim 相关测试 | 保护版本、幂等、checksum、ready gate 和资源清理约束 |
| Benchmark | `test_benchmark_v34_metrics.py` | 保护结果 schema、admission、指标聚合和 guardrail |

当前完整命令：

```bash
.venv/bin/python -m pytest -q offload/tests
```

删除测试需要同时满足：对应实现已经删除、所有入口不再引用、替代测试覆盖相同状态与失败
路径。文件名较早或模块尚未进入统一 orchestrator，均不能单独作为删除依据。
