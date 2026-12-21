# TrainingRSI 实验命令与任务参数

本文说明本地回归、昇腾双机部署与通用配置。Mac 通过 SSH 启动 H100 训练的环境、参数与验收口径见 [H100 实验指南](h100.md)。

## 本地验证

在 Skill 根目录用安装了 PyYAML 的 Python 执行。`--offline` 仅用于 `replay` 后端的合成回归，无需模型服务、训练设备或外部知识。

```bash
root=$(mktemp -d)
python scripts/run.py run examples/task.yaml --root "$root/search" --offline
python scripts/run.py status "$root/search"
python scripts/run.py resume "$root/search"
python scripts/run.py export "$root/search" --out "$root/delivery"
python scripts/run.py reproduce "$root/delivery/reproduce" --root "$root/fresh"
cat "$root/delivery/comparison/summary.md"
```

[离线样例](../examples/task.yaml)的时间、loss、显存和数据标识全部为合成数据。应看到 20 次模拟启动、0 次失败、`stable_speedup`。初始基线的重算与通信并发，移除 70 ms 的重算预计节省 10 ms，样例给出的实际差值为 8 ms。再次 `resume` 不会追加实验。单独 `reproduce` 只做一次独立启动和数值核验，提速结论来自搜索中的配对复测。

| 想核对的内容 | 文件 |
|---|---|
| 运行条件、参考、基线、最终选择 | `search/task.json`、`delivery/history/refs.jsonl` |
| 决策与版本记录 | `delivery/history/{turns,choices,job_results,decisions,opportunities,plans,orders}.jsonl`，有记录才生成对应文件 |
| 预测、验证与波动 | `delivery/history/{predictions,feedback,reviews,experiments,comparisons}.jsonl`、`delivery/comparison/metrics.json` |
| 原始训练回执及大轨迹 | `search/runs/<run_id>/`，导出包的 `delivery/history/runs/<run_id>/` 保留回执、运行参数和采集摘要，大轨迹留在采集节点 |
| 复跑所需的输入 | `delivery/reproduce/` 下的任务快照、配置、方案、数值参考、摘要和可选补丁 |

## 启动与恢复

真实训练默认使用 FlagScale-Agent 已配置的模型服务。可在 `run` 时指定 `--agent openai` 或 `--agent anthropic`。`resume` 沿用原模式。模型服务中断时保留任务根目录，服务恢复后用 `python scripts/run.py resume <任务根目录>` 继续。

任务根目录保存 SQLite 记录、版本配置和每次运行的回执。同一目录只允许一个控制器写入。退出码 0 表示命令完成，1 表示结果为 `blocked*`，2 表示输入、环境或待恢复作业需要处理。`baseline_only` 表示只有基线通过交付验证。

## 昇腾双机

[双机样例](../examples/ascend_pair.yaml)会启动真实训练。它适用于已配对的两个训练容器，每节点 16 个逻辑 NPU，控制器运行在 master。部署环境需有 `run_from_master.py` 及相邻的 `baseline/`、支持 `profile` 的采集环境和对应的 Megatron 训练栈。这些由训练镜像提供。当前适配器面向两个独立文件系统，要求两端可写同名绝对路径。先按实际任务修改样例中的容量、预算与数值容差。控制器及训练端都要能读到对应版本的源码。

```bash
python scripts/run.py run examples/ascend_pair.yaml --root /root/experiments/training-rsi-pilot
```

- `model.spec`、`data.spec`、`update.spec` 和 `cluster.inventory` 可引用相对任务文件的 YAML。训练模板默认取启动器旁的 `baseline/train.yaml`，也可用 `cluster.template` 指定。模型和优化器约束合入 `train.model`，数据参数合入 `train.data`。模板、补丁和入口均为受信任的本地训练代码，只对可信任务执行。
- 布局示例从模板派生，也可指定 `search.layouts`，每项用 `tp/pp/cp/ep/etp/mbs`，省略轴为 1。每个实验单独建目录，核对两端入口文件、摘要、实际导入模块、并行参数、有效样本、逐卡峰值及预热后的完整更新窗口。
- 对使用单进程 map-style DataLoader 的任务，观察器按 DP 和微批还原全局样本索引。其他数据管线由训练校验器逐步提供 `sample_id`。非等长 mock 数据还需在 `validation.json` 的每条更新提供有效 `tokens`。不同分片的初始化参数无法直接比对时，校验器需提供统一的 `initial_id`。续训需提供 `checkpoint`、`digest` 和以样本计的 `data_cursor`，并由校验器返回 `checkpoint_digest`。
- `search.profile_ranks` 只限定采集范围，采集时仍占用全部设备。Skill 读取各 `traces/rank-<rank>/` 下的 `capture.json` 和单份 `kernel_details.csv`，按设备和训练步分别汇总热点与时间区间并集。缺少步号的行标记为 `unassigned`。可选的 `profile/evidence.json` 使用离线样例中的 `trace` 结构。
- `search.selective_extra_gib` 是选择性重算的逐卡额外激活上界，接受所有卡共用的标量或与设备数等长的数组。`search.switch_extra_gib` 按 `overlap_grad_reduce`、`overlap_param_gather` 和 `tp_comm_overlap` 分别提供逐卡上界数组。单位均为 GiB。
- 启动器使用 `search.timeout_s` 作为单次训练超时，默认 1800 秒。卡时按训练工作目录出现后到收集结束的区间估计。

恢复时按运行 ID 查询已提交的作业。若未收到终态回执，检查对应的 `handle.json` 和 `supervisor.log`，待回执落盘再恢复。若监督进程也已丢失，需要先核实两端作业终态。程序不会自动重提状态不明的作业。

## 通用测量与预算参数

| YAML 字段 | 单位与约束 |
|---|---|
| `measurement.warmup_updates`、`timed_updates` | 正式窗口的预热步数与计时步数，合计至少 3 步。计时至少 1 步 |
| `measurement.screen` | 同名的两个步数字段，预热至少 1 步，计时至少 2 步，总步数不超过正式窗口。省略时沿用正式窗口。H100 必填 |
| `measurement.pairs`、`min_delta_ms` | 交替配对次数至少 2。最小配对节省时间须同时大于两组各自的极差和 `min_delta_ms`（默认 0 毫秒） |
| `budget.max_runs`、`wall_minutes`、`device_hours` | 提交次数、总分钟数和设备小时数。后两项在提交前按 `search.estimate_s` 估算，默认取单次超时秒数 |
| `search.max_decisions`、`max_depth` | 决策次数上限默认 64，版本深度上限默认 4 |

## 源码与外部知识接入

`search.sources` 配置只读模块。`search.editable_modules` 仅列出允许改写和执行的模块，并提供逐卡显存开销上界。两者均按任务文件相对路径冻结源码，下例按两张卡列出 `extra_gib`。补丁在私有副本中生成，经过语法、源文件摘要和显存检查。执行生成的 Python 代码仍需隔离的受信训练环境。

```yaml
search:
  sources:
    example.model: {source: ./example/model.py}
  editable_modules:
    example.layers: {source: ./example/layers.py, extra_gib: [1, 1]}
```

外部知识模块可通过 Python 传入 `Controller(state, reader=lookup)`。同步接口 `lookup(query)` 接收阶段、模型、集群及本轮调查范围，返回包含 `id`、`version` 和 `suggestion` 的记录。调用超时由读取方控制，异常或空结果不阻塞搜索。当前只读接入，知识生成和回写留给外部模块。

## 预声明补丁

可在 `search.patches` 下声明受控的 Python 叶模块改动。下例是格式说明，文件和匹配文本需换成实际任务内容。

```yaml
search:
  patches:
    reduce_copy:
      module: example.layers
      source: ./example/layers.py
      observation: "在调用前后核实 layout 和拷贝次数"
      extra_gib: [0, 0]
      replace:
        - before: "y = x.clone()"
          after: "y = x"  # 仅在已核实没有别名写入时适用
```

源文本必须唯一匹配。程序在运行目录生成候选模块，验证实际加载的基础源码摘要，再记录各 rank 的补丁摘要。原始 checkout 保持不变。微基准函数 `microbench.probe` 接受真实输入工厂、同步和数值比较回调，局部耗时单独记录。当前没有自动编译任意原生 kernel 的流程。

在仓库根目录运行 `python -m pytest -q tests/training_rsi` 可验证离线搜索、合约派发、模拟双机回执和异常恢复。
