# E1c：单张 RTX 4090 的真实 SWE-Bench trace 采集

## 研究目标

E1c 为后续 TTL 离线优化采集真实事件。对一次有效工具操作 `i`，定义缓存空闲
间隔：

```text
D_i = 下一次模型请求到达时间 - 当前模型响应完成时间
```

当前模型响应给出工具命令，下一次模型请求在命令执行并返回观察结果后到达。这个
间隔覆盖 Docker 内真实命令耗时，以及 agent 序列化和本机请求开销。它对应结果
进入缓存后等待下一次复用的实际驻留窗口，无法单独解释成纯命令运行时间。

每条 server 事件同时记录 `request_id`、`job_id`、wall clock 和 monotonic clock。
trajectory 保留 OpenAI response ID。提取器按 `request_id` 精确关联，间隔计算优先
使用 monotonic clock，避免系统时钟调整污染标签。

## 本地数据与硬件边界

- 任务元数据固定为
  `/home/data/25_oyzx/Agentrix/benchmark/data/swebench_verified.jsonl`，共 500 条；
- 模型固定为本地 Qwen3-8B；
- 仅暴露一张 RTX 4090，tensor parallel size 固定为 1；
- smoke 使用 FCFS、1 worker、`max_num_seqs=1`、最多 6 个 agent step；
- 模型调用 retry 固定为 1，采集器没有自动重跑；
- 启动前 GPU 显存占用不得超过 1024 MiB，利用率不得超过 20%；
- Docker、server 启动、单任务和 shutdown 均有硬超时。

当前 smoke 只验证一条任务的端到端链路。它无法估计 ML 相对 per-tool ECDF 的
收益，也无法代表高压负载。

## 默认入口

先运行只读预检。该命令检查模型、数据、端口、GPU、Docker、磁盘和任务镜像，
不会启动 vLLM 或 SWE agent：

```bash
.venv/bin/python experiments/e1c/collect.py
```

预检通过后，显式启动单任务真实采集：

```bash
.venv/bin/python experiments/e1c/collect.py --execute
```

`--execute` 可能拉取一个 SWE-Bench Docker image，并在 GPU 上加载 Qwen3-8B。
已有 run ID 永远不会被覆盖。中断或失败的目录作为审计证据保留；后续重跑需新建
带新 run ID 的配置。

README 不提供全量一键命令。单卡采集需要按可恢复 block 推进，前一阶段 gate
通过后再冻结下一阶段配置。

## 阶段与晋升门槛

| 阶段 | 规模 | 单卡并发上限 | 目的 | 晋升条件 |
|---|---:|---:|---|---|
| smoke | 1 | 1 | 验证 server、agent、Docker 和精确关联 | 至少 1 个真实 reuse gap；所有请求精确关联；无丢失程序 |
| canary | 5 | 1 | 检查多 repo 字段覆盖和失败模式 | 5 条任务、5 个 repo 均完整；每任务至少 2 gaps、总计至少 20；硬故障为 0 |
| pilot | 30 | 4 | 估计 gap 数量、特征覆盖和单卡稳定并发 | 冻结负载生成器；无 OOM；有效事件量足以做分组交叉验证 |
| main | 180，最多 225 | 12 | 形成 confirmatory trace | 按 20-task block 采集；block 独立哈希；预注册后合并 |

pilot 进入 Poisson 到达模式前，还需要加入显式 admission cap，并记录 scheduled、
admitted 和 actual request arrival 三类时间。完成这项约束后，负载压力与工具耗时
属性才能分开分析。

## 完整性 gate

一个 bundle 通过 smoke 需要满足：

- `scheduler_timestamps` 原子快照与 append-only journal 均存在；
- 每个任务有 trajectory；
- trajectory response ID 与 scheduler request ID 顺序完全一致；
- 没有 positional fallback、未匹配 server request、跳过程序或 timing mismatch；
- 所有 response ID 都与 server request ID 一一对应；
- 有效 fenced-bash action 生成 TTL 事件，无 action response 单独计数；
- 至少存在一个 `outcome=reuse` 且 `duration_origin` 为
  `measured_server_inter_request`。

无 action response 不触发工具执行，也没有对应的 TTL 决策。提取器按原 request
索引跳过该 response，同时保留同一程序中其他有效 action 的事件；前后 request ID
仍需完整、有序、一一对应。这个筛选只使用当前 response 的动作语法，不读取后续
gap 或任务结果。

canary 采用 collection config v3 和 bundle audit v4 gate，另外要求任务、trajectory、
scheduler job、canonical program 和 repo 集合精确一致。每个程序的 `api_calls`、
assistant responses、server arrivals 与 server departures 必须相等；valid-action 数
必须等于 canonical events，并且调用数不超过 `step_limit=10`。
`Submitted` 与 `LimitsExceeded` 是允许的任务终态；后者记录为强制截尾。context
overflow、CUDA OOM、job/model timeout 和未分类异常的允许数量均为 0。工具命令自身
的 execution timeout 单独计数，不与任务级 timeout 合并。

首个 5-task canary
`e1c_20260728_canary_qwen3_8b_single_4090_step10` 保持冻结，判定为
`TRACE_INTEGRITY_FAIL`。其 50 个请求完整精确关联，但 3 个任务各有一次输出在 token
上限处截断、未产生 action；旧 adapter 因此丢弃三个完整程序。修订后的 adapter
保留 5 个程序的 42 个 valid-action events 和 37 个 reuse gaps。版本化 re-audit 必须
先核对源 manifest 的全部 output hash，并把新 canonical 与审计写入新的 result run；
源 raw/result 不会被修改。

最终只读审计结果为
`e1c_20260728_canary_qwen3_8b_single_4090_step10_reaudit_v4`，使用
`ml_ttl_e1c_bundle_audit_v4`，判定为 `TRACE_CANARY_PASS`。该结果验证了源 manifest
全部 output hash，保留 5 个程序、5 个 repo、42 个 valid-action events 和 37 个
reuse gaps。`reaudit_v3` 是已冻结的中间方法版本，后续 provenance 与 main freeze
只引用 `reaudit_v4`。

## Pilot b0 v2 失败与 DGP v3

首个 pilot block
`e1c_20260728_pilot_b0_qwen3_8b_single_4090_v2` 保持 immutable，最终判定为
`TRACE_INTEGRITY_FAIL`。10 个任务产生 82 个 assistant responses，其中 10 个响应以
`finish_reason=length` 结束且没有 action；有效事件仍形成 63 个 reuse gaps。另有 1 个
`ContextLengthExceeded`，因此 action 与 context 两类硬 gate 均未通过。63 个 gaps
只能用于采集产率诊断，不能把这个 block 晋升或与后续 v3 block 合并。

冻结轨迹支持两个根因：

- 10 个 length responses 全部停留在未闭合的 `<think>` 内，没有 fenced-bash
  action；Qwen3 默认 thinking 消耗了 2,048-token completion budget；
- `pylint-dev__pylint-6528` 的工具命令超时后，旧 `timeout_template` 把 366,010
  字符的部分输出原样写回消息，绕过普通 observation 的截断，下一请求达到
  109,431 input tokens，超过冻结的 `max_model_len=16384`。

DGP v3 固定为 `qwen3_soft_nothink_obs2k_v3`：

- system prompt 末尾加入 Qwen3 `/no_think` soft switch；
- 普通 observation 与 timeout observation 使用相同的 2,000-character cap，分别
  保留 head 1,000 和 tail 1,000 字符；
- `max_completion_tokens=2048`、`max_model_len=16384`、step limit 与负载参数保持
  不变。

2k cap 会改变模型下一轮看到的观察内容，可能改变动作选择、程序路径和
`previous_observation_chars` 分布。因此 v2 与 v3 属于不同的数据生成过程，禁止合并
训练、统计产率或 promotion。pilot 和 main 一旦采用 v3，后续 block 必须继续冻结
同一 agent YAML 与 DGP 声明。

针对上述失败任务的 repair canary
`e1c_20260728_pilot_repair_canary_qwen3_8b_single_4090_v3` 已通过：5 个任务覆盖 5 个
repo，共 50 个 valid actions、45 个 reuse gaps、0 个 invalid actions、0 个非空或
未闭合 thinking block、0 个 context failure。一个工具 execution timeout 被 2k
timeout template 有界记录，没有演变成任务级 timeout 或 context failure。结果判定为
`TRACE_CANARY_PASS`，manifest 中 22 个 outputs 的 SHA-256 均已独立复核通过。

repair canary 已通过，以下命令保留用于复核其冻结配置；已有 run ID 不得执行第二次
采集：

```bash
.venv/bin/python experiments/e1c/collect.py \
  --config experiments/e1c/configs/canary_pilot_repair_single_4090_v3.json
```

repair canary 的 gate 和额外 empty-thinking 检查通过后，pilot 默认配置依次为：

```bash
.venv/bin/python experiments/e1c/collect.py \
  --config experiments/e1c/configs/pilot_b0_single_4090_v3.json

.venv/bin/python experiments/e1c/collect.py \
  --config experiments/e1c/configs/pilot_b1_single_4090_v3.json

.venv/bin/python experiments/e1c/collect.py \
  --config experiments/e1c/configs/pilot_b2_single_4090_v3.json
```

每条命令先执行只读预检；确认 `passed=true` 后，对同一命令增加 `--execute`。只在
前一 block 获得 stage pass 且 manifest hash 全部复核通过后进入下一 block。采集前、
镜像拉取后分别检查 raw、result 和 Docker root 所在文件系统；运行结束时再次核对
Docker image ID。

## 输出布局

```text
data/e1/swebench_real/runs/<run_id>/
├── config/resolved.json
├── dataset/train.jsonl
├── server/scheduler_events.jsonl
├── server/scheduler_timestamps
├── trajectories/<instance_id>/<instance_id>.traj.json
├── canonical/events.jsonl
└── logs/

results/e1c/<run_id>/
├── summary/preflight.json
├── summary/status.json
├── summary/bundle_audit.json
├── report/E1C_COLLECTION.md
├── env/environment.json
└── hashes/MANIFEST.json
```

raw trace、冻结任务副本、代码/模型配置哈希和 Docker image ID 共同构成一次可审计
采集。只有通过 gate 的 block 才能晋升为 E1 训练与测试输入。
