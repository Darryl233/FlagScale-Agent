# TrainingRSI 训练优化

`run` 从训练任务生成布局，选择数值参考和初始性能基线。主 Agent 依据各起点的证据决定调查、设计、试跑或复测的顺序和范围，也可提前收尾。任务根目录保留 SQLite 记录、每个版本的配置以及每次运行的回执。

## 本地验证

在 Skill 根目录用安装了 PyYAML 的 Python 执行。下面的路径通过 `mktemp` 创建，每次都能从空目录开始。显式选择 --offline 才使用合成回归流程，无需模型服务、训练设备或外部知识。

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
| 每次派单、优化点和方案的来历 | `delivery/history/{turns,choices,job_results,decisions,opportunities,plans,orders}.jsonl`，有记录才生成对应文件 |
| 预测、验证与波动 | `delivery/history/{predictions,feedback,experiments,comparisons}.jsonl`、`delivery/comparison/metrics.json` |
| 原始训练回执及大轨迹 | `search/runs/<run_id>/`，导出包保留回执、运行参数和采集摘要，大轨迹留在采集节点 |
| 复跑所需的输入 | `delivery/reproduce/` 下的任务快照、配置、方案、数值参考、摘要和可选补丁 |

退出码 0 表示命令完成，1 表示未建立可交付结果，2 表示输入、环境或待恢复作业需要处理。若候选未通过，且基线能独立复跑，返回 `baseline_only`。同一任务只有一个控制器可写。恢复时先按 ID 查已提交的作业，已提交但未收到终态回执的运行会阻止重复启动。检查对应的 `handle.json` 和 `supervisor.log`，待回执落盘再恢复。若监督进程也已丢失，需要先核实两端作业终态，程序不会自动重提状态不明的作业。

## 昇腾双机

[双机样例](../examples/ascend_pair.yaml)会启动真实训练。它适用于已配对的两个训练容器，每节点 16 个逻辑 NPU，控制器运行在 master。部署环境需有 `run_from_master.py` 及相邻的 `baseline/`、支持 `profile` 的采集环境和对应的 Megatron 训练栈。这些由训练镜像提供。当前适配器面向两个独立文件系统，要求两端可写同名绝对路径。先按实际任务修改样例中的容量、预算与数值容差。控制器及训练端都要能读到对应版本的源码。

```bash
python scripts/run.py run examples/ascend_pair.yaml --root /root/experiments/training-rsi-pilot
```

- `model.spec`、`data.spec`、`update.spec` 和 `cluster.inventory` 可引用相对任务文件的 YAML。训练模板默认取启动器旁的 `baseline/train.yaml`，也可用 `cluster.template` 指定。模型和优化器约束合入 `train.model`，数据参数合入 `train.data`。模板、补丁和入口均为受信任的本地训练代码，只对可信任务执行。
- 主 Agent 可以构造模板示例以外的布局。初始示例从模板派生，也可指定 `search.layouts`，每项用 `tp/pp/cp/ep/etp/mbs`，省略轴为 1。第一个合法布局承担数值参考。每个实验单独建目录，核对两端入口文件、摘要、实际导入模块、并行参数、有效样本、逐卡峰值及预热后的完整更新窗口。
- 对使用单进程 map-style DataLoader 的任务，观察器按 DP 和微批还原全局样本索引。其他数据管线由训练校验器逐步提供 `sample_id`。非等长 mock 数据还需在 `validation.json` 的每条更新提供有效 `tokens`。不同分片的初始化参数无法直接比对时，校验器需提供统一的 `initial_id`。续训需提供 `checkpoint`、`digest` 和以样本计的 `data_cursor`，并由校验器返回 `checkpoint_digest`。
- `profile_ranks` 只限定采集范围。取证仍占用全部设备。Skill 读取各 `traces/rank-<rank>/` 下的 `capture.json` 和单份 `kernel_details.csv`，按设备和训练步分别汇总热点与时间区间并集。缺少步号的行标记为 `unassigned`。只采集到热点时不推断完整的跨卡依赖。若目标入口提供 `profile/evidence.json`，按离线样例中的 `trace` 结构提供带出处的事件与改法。否则全量重算配置会提出选择性重算对照。需给出 `search.selective_extra_gib` 的逐卡额外激活上界，可用每卡通用的标量或与设备数等长的数组。未知时暂缓方案并记录缺失的证据。上界应来自该布局的证据。
- 证据中的 `measurement_request` 可指定 `global_ranks`、`skip_steps`、`steps` 和 `reason`。主 Agent 决定是否补采、何时停止和是否改查其他起点。每次补采独立保存证据。试跑的整步预测误差和逐卡峰值差异会返回主 Agent，供后续派单参考。
- `budget.max_runs` 限制提交次数。`wall_minutes` 与 `device_hours` 用于派单前估算，受 `search.estimate_s` 和实际运行时长偏差影响。启动器使用 `search.timeout_s` 作为单次训练超时。卡时按训练工作目录出现后到收集结束的区间估计。复测的最小配对差值须大于两组各自的极差和 `min_delta_ms`，才记为稳定收益。

## 模型与知识接入

真实搜索默认使用配置中的模型。也可指定 `--agent openai` 或 `--agent anthropic`。恢复时沿用原模式。模型不可用时保留现场。恢复模型服务后执行 `resume`，重试未完成的决策。已确认的工作单按原编号续跑。主 Agent 重新派发 trial 会创建新实验，计入预算。主 Agent 根据实测自主选择动作，控制器把每轮简报、决策、工作单结果和后续证据写入 briefs、choices、job_results 和 turns。每次派发使用独立的 ReAct 会话，可多次查看证据、搜索指定文件、加载已有 Skill。上一轮的事实和决定通过共享状态交接。

`search.max_decisions` 限制主 Agent 的决策次数，默认 64。达到上限时尝试交付已验证结果。`max_depth` 默认 4。开关的逐卡显存上界在 `search.switch_extra_gib` 中按 overlap_grad_reduce、overlap_param_gather、tp_comm_overlap 提供。缺少容量证据的候选不提交。

如需研究源码，在 `search.sources` 指定只读模块。只有明确允许模型改写和运行的模块才放进 `editable_modules`。两者均按任务文件相对路径冻结源码。模型仅能编辑私有副本，补丁通过语法、源文件摘要及显存检查后可被安排在训练环境执行。这不是代码沙箱，运行模型生成的 Python 代码应使用隔离的受信训练环境。未声明可编辑模块时不生成新代码补丁。

```yaml
search:
  sources:
    example.model: {source: ./example/model.py}
  editable_modules:
    example.layers: {source: ./example/layers.py, extra_gib: [1, 1]}
```

外部知识模块可通过 Python 传入 `Controller(state, reader=lookup)`。同步接口 `lookup(query)` 接收阶段、模型、集群及本轮调查范围，返回包含 `id`、`version` 和 `suggestion` 的记录。调用超时由读取方控制，异常或空结果不阻塞搜索。当前只读接入，知识生成和回写留给外部模块。

## 扩展候选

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

源文本必须唯一匹配。程序在运行目录生成候选模块，验证实际加载的基础源码摘要，再记录各 rank 的补丁摘要。原始 checkout 保持不变。优化点可用 `requires` 和 `conflicts` 声明依赖和互斥，设计 Worker 依据观测决定如何组合，程序独立核对依赖、冲突和逐卡容量。微基准函数 `microbench.probe` 接受真实输入工厂、同步和数值比较回调，局部耗时单独记录。当前没有自动编译任意原生 kernel 的流程。

在仓库根目录运行 `python -m pytest -q tests/training_rsi` 可验证离线搜索、合约派发、模拟双机回执和异常恢复。
