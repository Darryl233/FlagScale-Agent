# TrainingRSI 工具使用说明

## 本地命令

`cli` 为 Skill 下 `scripts/run.py` 的绝对路径，`task` 为本次外部 YAML 的绝对路径，`root` 为独立工作目录。下表中的 `exp` 表示 `$root/search`。从原生会话通过 `shell` 调用 Python 命令。命令结束即返回，不调用模型。

| 操作 | 命令 | 输出或副作用 |
|---|---|---|
| 预检 | `python "$cli" preflight "$task" --root "$root/probe"` | 适用于支持预检的执行方式，只读探测，不提交训练 |
| 初始化 | `python "$cli" init "$task" --root "$exp"` | 新目录冻结输入和资源，创建账本，不提交训练 |
| 状态 | `python "$cli" status "$exp"` | 启动次数、设备小时、未决运行 pending、未完成请求 unfinished、结果 |
| 当前快照 | `python "$cli" snapshot "$exp"` | 输出当前任务、限制、观测、方案、反馈、对照和证据路径 |
| 定向快照 | `python "$cli" snapshot "$exp" --json "$job"` | job 为工作单 JSON。可以重定向到本次工作单的独立文件 |
| 单项操作 | `python "$cli" apply "$exp" --file "$request"` | request 为实验目录内的普通 JSON 文件。也可用 `--json "$json"` |
| 恢复 | `python "$cli" resume "$exp"` | 续办已有请求，包括其中尚未完成的配对。无未决请求时只检查初始化与状态 |
| 导出 | `python "$cli" export "$exp" --out "$root/delivery"` | 已结束的实验导出至新目录 |
| 独立复跑 | `python "$cli" reproduce "$root/delivery/reproduce" --root "$root/fresh"` | 核对交付包摘要与配置，在新目录执行一次复跑 |

命令返回码 0 表示工具完成。检查 JSON 中的 `valid`、`reason`、`deferred` 和 `outcome` 判断实验结果。返回码 1 表示结束时报告阻塞，2 表示输入、环境、权限或未决作业需要处理。耗时长的命令可使用原生后台 shell 和 `shell_jobs` 查询。先检查原进程、`status` 与回执，状态未知时禁止换编号重提。旧版任务目录和复跑包用创建它们的版本恢复。新旧版本不能同时申请设备。

## 任务与快照

任务书使用 `schema_version: 2`。启动前按下表核对环境。工具只接受已安装的适配器及其支持的组合。任务书不能指定新的工具代码，也不能扩大本地授权范围。

| 字段 | 用途 |
|---|---|
| `hardware` | `type` 选择设备接口，`model` 指定型号。按设备接口填写互联要求和计算 MFU 用的单卡峰值 `bf16_peak_tflops_per_device` |
| `cluster` | `world_size` 为总 rank 数，`devices_per_node` 为每机设备数，`capacity_gib` 为单卡上限或按 rank 排列的上限。按需提供授权节点池 `hosts` |
| `execution` | `type` 选择提交方式，另填该方式所需的运行环境、挂载目录或启动器 |
| `framework` | `type` 选择训练参数和回执格式，另填框架根目录和入口模块，或指定受信任的训练模板 |

`snapshot` 分别返回这四部分的可见信息。换设备或运行环境时使用新任务目录，重新预检、建立参考并测量基线。恢复沿用账本中冻结的输入和已绑定资源。不要修改旧账本或将跨环境结果视为配对数据。

- 其余必填字段为 `task_id`、`model`、`data`、`initial_state`、`update`、`numerics` 和 `measurement`。可用 `model.spec`、`data.spec`、`update.spec`、`cluster.inventory` 引用受信任的 YAML。相对路径以任务文件为基准。可选 `guide` 为同目录 Markdown 文件名，首次加载时冻结。
- `measurement.smoke_updates` 指定检查步数。`warmup_updates` 与 `timed_updates` 指定正式预热和计时长度，可另配短窗口 `measurement.screen`。`pairs` 和 `min_delta_ms` 是配对次数与最小步时差。
- `budget.max_runs`、`wall_minutes`、`device_hours` 限制次数、分钟和设备小时。`search.estimate_s` 和 `timeout_s` 是单次预算估计和执行或查询时限。快照的 `limits` 和 `used` 提供限制与用量。
- 工作单可含 `id`、`role`、`goal`、`plan_id`、`run_id`。用 `read_file` 读取快照 `files` 中的实际路径。键包括 `task/guide.md`、`config/<plan_id>`、`trace/<run_id>`、`history/<id>` 和 `source/<模块名>`。事件预览只显示部分条目。
- `search.sources` 为只读源码，`search.editable_modules` 和 `search.patches` 声明可修改的模块副本和已有补丁。`source` 指向 Python 文件，`extra_gib` 按全局 rank 提供额外显存上界。补丁只能在授权隔离环境中运行。

## 原生派发接口

1. 用 `spawn_worker` 创建单个合同，或把独立合同放入 `dispatch_many` 的 `specs`，按需设置 `degree`。每份合同都设 `goal`、`constraints.skill_role`、`constraints.writable`、`inputs`、`output_ptr`、`acceptance`、`deadline_minutes`。角色名见 Skill 入口。不要用 `constraints.role` 传递 Skill 角色。
2. 为每份工作单单独建目录。用 `inputs` 中的 `{"kind":"path","value":"绝对路径"}` 传定向快照、工具说明和必要证据。用 `kind=value` 传输出格式和授权边界。将可写范围限定到本单输出目录，`output_ptr` 指向其中的新 JSON 文件。指定独立验收命令，检查 JSON 结构、任务和证据编号。不要把工作单或产物文本直接插入 shell 命令。
3. Worker 通过 `write_file` 写入产物，用 `report_result` 提交 `summary` 和 `files_written`。建议产物包含操作建议和依据，证据不足可报告缺口。Worker 不写实验账本。原生合同约束不构成操作系统沙箱。
4. 单个任务用 `poll_tasks(action="check", task_id=...)` 验收。并发任务用 `dispatch_many(action="poll", dispatch_id=...)` 轮询至完成，按返回的文件指针检查结果。失败或被拒绝的任务可用 `resume_child` 附消息续办。父会话核对产物后，另建请求文件提交。不要直接执行未审查的 Worker 输出。

## apply 请求

一次只接受一个 JSON 对象。公共字段为唯一 `id`（1 至 80 位字母、数字、下划线或连字符）、`action` 和非空 `reason`。可附 `task_id` 核对任务。相同编号和相同内容重试复用原结果，已拒绝的请求修正后用新编号。存在未决请求时先恢复。原生子进程只可调用查询命令。

| action | 附加字段与返回值 |
|---|---|
| `layout` | `layout` 包含 `tp, pp, cp, ep, etp, mbs` 六个正整数。支持时可附顶层 `edits` 使用 `execution_options`，初筛禁用补丁。只保存方案并返回 `plan_id` |
| `measure` | `plan_id` 与 `kind`，返回一次运行的 `run_id`、有效性和观测。见下表 |
| `baseline` | `plan_id` 必须通过初筛，且已尝试的不同布局数达到 `limits.min_layouts`。写入一次，不做排序或额外复测 |
| `attribute` | `plan_id, run_id, points`，可附 `measurement_request`。返回机会编号列表 `opportunities` |
| `design` | 已测父方案 `plan_id`、同一父方案的 `opportunities` 编号、`edits` 和 `validation`。返回方案编号与显存预测，证据不足时返回 `deferred` |
| `compare` | `control` 与 `candidate` 是两个不同方案的编号。`purpose` 为 `baseline_tie`（短窗口）、`candidate` 或 `delivery`（正式窗口）。按任务指定对数交替执行 AB、BA。返回 `series_id`、逐对步时、噪声与 `stable`，不改变最佳方案 |
| `promote` | `plan_id` 与 `series_ids`。要求提供相对冻结基线和当前最佳的稳定 `candidate` 对照，二者相同只需一组 |
| `finish` | `outcome=stable_speedup` 需指定已晋升的 `plan_id`、相对基线的稳定 `delivery` 对照 `series_id` 和之后的有效复跑 `run_id`。`baseline_only` 需指定基线和有效复跑。`blocked_原因` 只填结果和公共字段，原因用小写英文与下划线。不会补跑或回退 |

| measure.kind | 输入约束 |
|---|---|
| `smoke` | 可运行性检查，不产生性能结论 |
| `screen_reference` | 从未打补丁的初始布局采集短数值参考。通过后冻结，同一窗口覆盖全程时也用于正式测量 |
| `screen` | 对初始布局做短测量，逐步核对短参考 |
| `profile` | 已通过初筛或试跑的方案。可附 `capture`，含 `global_ranks, skip_steps, steps`，窗口限于预热后计时区间。补采可附同方案的 `follow_up_of` 运行编号 |
| `trial` | 对显存校验通过的设计方案做一次短测量，记录预测残差 |
| `reference` | 有独立短窗口时，显式指定短参考原方案采集完整正式参考。通过后冻结 |
| `reproduce` | 用完整正式参考对指定的已测方案复跑一次，不改变交付状态 |

`points` 每项用唯一 `name`，填写 `source`（本次事件键或整次运行编号）、`observation`、`hypothesis`、`conditions`、`level`（distributed、model、kernel）和 `type`（memory、schedule、compute）。`requires`、`conflicts` 为机会名称数组。空数组可附补测请求，格式为 `capture` 的三个字段加 `reason`。

`design` 的 `edits` 只写相对父方案的变化。有 `execution_options` 时，可用顶层 `layout` 改变六轴，且要给出 `estimate`，包含按 rank 排列的 `peak_gib`、整步 `step_ms`、`uncertainty_ms` 和推导依据 `basis`。其他框架适配器依据授权开销上界和证据估算。已有补丁写入 `edits.patch`。新改动用顶层 `module` 和 `replacement` 提供授权模块名及完整替换文本，不同时指定已有补丁。

## 核对结果

`task.json`、`facts/cluster.json`、`plans/`、`orders/` 和 `runs/<run_id>/receipt.json` 保存冻结输入、资源、方案、运行单和回执。导出的 `history/requests.jsonl` 与 `history/turns.jsonl` 按请求编号对应输入与结果。`comparison/summary.md` 和 `comparison/metrics.json` 汇总已验证结果。交付通过后才有 `reproduce/`。
