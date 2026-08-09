# E1c main 冻结与采集分片

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: experiment specification and reproducibility
- Origin Date: 2026-07-28
- Verification Status: MAIN_S00_PRE_WORKLOAD_RETRY_AMENDMENT
- Freeze Spec: `../../experiments/e1c/configs/main_freeze_spec_v5.json`

## promotion 只决定样本量

main 生成器只接受通过硬 gate 的 `MAIN_180` 或 `MAIN_225`。promotion 中的 gap
数量决定使用预先声明的 180 或 225 分支；任务身份选择不读取 latency、TTL 收益、
预测指标、工具关联、仓库关联或任务结果。`PILOT_STOP` 会直接终止冻结。

生成器会重新执行 blinded promotion audit，重新核对三个 pilot raw/result manifest，
并要求 raw selection、三份 pilot 配置和 pilot selection manifest 的 30 个任务完全
一致。smoke、canary 和 pilot 的并集必须恰好为 35 个开发任务。

## v3 机械修订

v2 spec、preregistration 和 sidecar 在 pilot b0 之前冻结，并继续原样保留。真实
collector 生成的 `resolved.json` 在顶层增加 `executed_at_utc`、`command`、
`raw_run` 和 `result_run`；这些字段随 block 和执行目录变化，不属于预注册的数据生成
过程。v3 唯一的逻辑修订为 `promotion invariant excludes collector-generated execution
metadata`，配置不变量计算会排除这四个顶层字段。

v3 生成器逐字段核对历史 v2 spec。除 schema、freeze ID、输出版本名、对应的新
payload 哈希和上述机械修订记录外，任务选择算法、promotion 阈值、DGP、开发任务
排除证据、分片设计和 claim boundary 必须与 v2 完全一致。runtime、agent、server、
integrity 或 DGP 的真实变化仍会使 promotion 失败。

## v4 一次性 retry2 证据映射

pilot b1 的初始运行在镜像拉取阶段失败，retry1 在 vLLM 启动阶段失败。两次失败
运行的 status、preflight 和 manifest 哈希均被 v4 spec 固定；generator 会逐项复核
manifest 输出，并要求两次运行的 `canonical/` 与 `trajectories/` 中没有文件。二者
没有进入 SWE-Bench workload。

成功的 retry2 配置与原 b1 配置仅允许 `run_id`、`source_id` 两个顶层字段不同。
v4 将 pilot block 1 精确绑定到 retry2，retry1 或任何其他身份都会失败关闭。该修订
发生在 blinded promotion 之后，已知 decision 为 `MAIN_180`；修订没有读取 latency、
TTL 收益、预测指标或任务 outcome 字段。

v4 保留 v3 的 scientific freeze ID、任务选择、planned split、shard 分配、DGP、输出
命名和两个 selection payload 哈希。它只更新可接受证据的运行身份。v1-v3 spec、
preregistration 和 sidecar 继续逐字节保留，v4 preregistration 另外冻结升级后的
generator 及其依赖。

## v5 main s00 pre-workload retry1

首次 main s00 在 Docker 镜像拉取阶段失败。v5 固定该运行的 status、preflight、
MANIFEST 和 MANIFEST 内每个输出的哈希，并要求 `server/`、`canonical/`、
`trajectories/` 中没有文件，同时要求 `logs/server.log`、`logs/workload.log` 不存在。
因此该尝试没有启动 vLLM server 或 SWE-Bench workload。

v5 直接复算完整 main freeze，使后续 s01-s17 也绑定当前 generator 的 v5 哈希链。
它要求 v4 selection payload 的 canonical JSON 和哈希逐字节复用，任务、执行顺序、
planned split、DGP、runtime、server、agent 和 integrity 均保持一致。所有 shard 仅
允许更新 `selection.selection_manifest` 和 `selection.freeze_spec_sha256` 两个 provenance
字段；s00 另外允许文件名、`run_id` 和 `source_id` 增加 `retry1`。

v5 preregistration 的记录阶段为 `after_main_s00_failed_before_workload`。该修订没有
使用任务 outcome、latency、TTL 收益或预测指标。v1-v4 spec、preregistration、
sidecar、promotion、v4 main freeze 和失败 s00 raw/result 均继续原样保留。

## 确定性任务选择

本地 SWE-Bench Verified 的允许字段投影固定为 `source_index`、`instance_id`、
`repo`、`problem_statement` 和 `created_at`，500 条记录的 SHA-256 为：

```text
ea1c1e88cad3ffab2dad73ece818576fb693a6fae4b1c8df385619e00fef32fd
```

选择规则如下：

1. 排除 35 个开发任务；
2. 按剩余任务数做仓库比例配额，每个仍有候选任务的仓库至少分配 5 个；
3. 仓库内按 `created_at`、`source_index`、`instance_id` 排序；
4. 从 `N` 个候选中选择 `q` 个时，选择秩
   `floor((2*k+1)*N/(2*q))`，其中 `k=0..q-1`；
5. 在采集之前，按仓库内时间顺序冻结 60/20/20 planned split。

源数据有 12 个仓库。Flask 唯一任务和 Seaborn 两个任务都已进入开发阶段，所以
confirmatory main 的最大可用覆盖为 10 个仓库。每个可用仓库至少 5 个任务，因此
train、validation 和 test 都覆盖这 10 个仓库。

真实元数据和 DGP v3 下，活动 v5 compatibility freeze 继续使用以下两条分支哈希：

```text
MAIN_180  bbac315ec85049d83a27d7ae026c37536f773b7e369f187c554f7cbe4f9a5b0b
MAIN_225  e9d24cde5fa97acc8e93fcaea5e42888d42e446c4f8500688e242552515bafad
```

冻结的 v2 历史值为：

```text
MAIN_180  1d5b318cb60d90c5fd42ef8347310d366d366a5f08b014d4f4bb2d608d4bd36b
MAIN_225  92ed30890a52bd481fedec1dcd3f8bdc8b5a3d0f7e7c5640a51f556b01bac989
```

冻结的 v1 历史值为：

```text
MAIN_180  dd92f7d5d65f33d8b6f452eb0dfa29e575f4bfed92fe25aaad88baf696fa5197
MAIN_225  6b4a44cb54c0a1d0e2c257d30cbc35a82b93fc6aac7932540cd93bce9312fdb5
```

v1 绑定 pilot v2 collection 配置。v2 和 v3 freeze 绑定原始三块 pilot v3 配置；v4
仅把 block 1 的运行身份更新为成功 retry2。它们均沿用最终 canary `reaudit_v4` 和
`qwen3_soft_nothink_obs2k_v3`。

## 采集 shard 与分析 block

每个 raw acquisition run 最多包含 10 个任务，继续使用 pilot 已验证的 4 workers 和
`max_num_seqs=4`。两个相邻 shard 共享一个 `analysis_block_id`，形成最多 20 个任务
的分析 block：

- `MAIN_180`：18 个 10-task shard，归入 9 个 20-task analysis block；
- `MAIN_225`：22 个 10-task shard 加 1 个 5-task shard，归入 11 个 20-task block
  和 1 个 5-task block。

这种布局控制一次镜像拉取的磁盘增量，也把一次 integrity failure 限制在最多 10 个
任务。每个 shard 仍要求启动前和拉取后至少 80 GiB 可用空间；collector 增加逐镜像
headroom gate 后无需修改冻结选择规则。

## 创建与验证

三个 pilot block 完成并生成 immutable promotion 文件后执行：

```bash
.venv/bin/python experiments/e1c/freeze_main.py create \
  --promotion results/e1c/<pilot-promotion>.json \
  --output-dir experiments/e1c/configs/main_20260729_v5
```

独立验证会重算 promotion、输入哈希、任务选择、payload、所有 collection config 和
顶层 manifest：

```bash
.venv/bin/python experiments/e1c/freeze_main.py verify \
  --output-dir experiments/e1c/configs/main_20260729_v5
```

输出目录使用 v5 标识。s00 文件名为
`main180_s00_single_4090_v3_retry1.json`；s01-s17 继续使用
`main180_s{shard_index:02d}_single_4090_v3.json`。`MAIN_180` 共生成 18 份配置。

输出目录必须尚不存在。中断后保留部分目录用于审计，后续使用新的版本目录。

## 进入离线 E1 前的强制检查

selection manifest 已按 `created_at` 冻结每个任务的 `planned_split`。当前
`grouped_chronological_split` 仍按 canonical `source_order` 排序，部分仓库的
`source_index` 与 `created_at` 顺序不同。main trace 采集可以先开始；合并 trace 并
运行 confirmatory E1 前，评估器必须直接读取并验证 manifest 的 planned split，或
加入等价的 `created_at` 排序实现。否则执行结果与协议中的时间外推目标不一致。
