# 实验产物管理

该目录只保存 benchmark 结论和最小复核证据。可执行代码全部位于
`offload/benchmarks/`。

## 保留内容

- 有明确日期、配置、统计口径和 claim boundary 的 Markdown 报告；
- 被保留报告直接引用的汇总 JSON；
- `results/.gitignore` 中的产物忽略规则。

## 不保留内容

- native、overlap、LangGraph 原始 trace；
- benchmark 日志和 GPU monitor 日志；
- smoke、dummy、dry-run、失败运行和中间修复版本；
- SSD KV payload、临时 I/O 目录和 Python cache。

原始 trace 如需长期复核，应归档到源码目录之外，并在报告中记录归档位置和 checksum。
新增结果前先完成最小 smoke；正式结果需要固定 model、dataset、sample、repeat、压力、
prefix-caching 和 baseline 配置。

当前保留结果见 [results/README.md](./results/README.md)。
