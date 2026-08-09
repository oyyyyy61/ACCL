# E1d 开发标定冻结记录

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-07-29
- Verification Status: FROZEN BEFORE EXECUTION
- Version Label: e1d_development_freeze_v1

## 冻结范围

`development_single_4090_v1.json` 在读取该 run 的任何 GPU latency 结果前冻结，
SHA-256 为：

```text
841f9c34605c011fe488efc61beef4980363675ba4d13e596a30231ba119dd1d
```

本配置在 E1d smoke 通过后设计，因此属于开发性标定。smoke 已观察到 256-token 和
1024-token 的正向 TTFT 节省，这一信息参与了长度范围、重复数和门控设置；开发 run
不能升级为独立确认性证据。

冻结项包括 prefix 长度、8 次 ABBA 配对、生成长度、engine 参数、bootstrap seed、
mechanism gates 和 claim boundary。任何修改必须使用新文件名、新 run ID 和新 sidecar。
