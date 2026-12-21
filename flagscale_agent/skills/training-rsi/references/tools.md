# TrainingRSI 工具使用说明

## 命令行

在 Skill 根目录运行。下文使用 `task` 表示外部任务 YAML 的绝对路径，`root` 表示本次实验的本地目录。脚本只读取指定任务。预检、首次运行和独立复跑分别使用独立输出目录。

| 目的 | 命令 | 行为 |
|---|---|---|
| 查看参数 | `python scripts/run.py --help` | 查看子命令及选项 |
| 预检 | `python scripts/run.py preflight "$task" --root "$root/probe"` | 适用于支持预检的远端后端。读取资源与输入信息，保存探测结果，不提交训练 |
| 新建实验 | `python scripts/run.py run "$task" --root "$root/search"` | 冻结输入并启动搜索。真实后端会使用训练设备 |
| 查看状态 | `python scripts/run.py status "$root/search"` | 查看运行次数、未决编号、设备小时和结果 |
| 恢复 | `python scripts/run.py resume "$root/search"` | 沿用原任务、模型选项和运行编号。不要重新提交状态未知的作业 |
| 导出 | `python scripts/run.py export "$root/search" --out "$root/delivery"` | 将已结束的实验导出至新目录 |
| 独立复跑 | `python scripts/run.py reproduce "$root/delivery/reproduce" --root "$root/fresh"` | 校验交付包摘要和配置，在新目录启动一次运行 |

`run` 默认使用已配置的模型服务，可用 `--agent openai` 或 `--agent anthropic` 指定服务。模型服务会接收本轮快照和选取的证据。`--offline` 只支持显式提供的合成回放数据。退出码 0 表示命令完成，1 表示实验结果被阻塞，2 表示输入、环境或待恢复作业需要处理。

## 任务参数

- 任务 YAML 包含 `schema_version`、`task_id`、`cluster`、`model`、`data`、`initial_state`、`update`、`numerics` 和 `measurement`。可选的 `guide` 是同目录下单个 Markdown 文件的文件名，首次运行时冻结到任务快照。相对路径以任务文件为基准。
- 可用 `model.spec`、`data.spec`、`update.spec` 和 `cluster.inventory` 引用受信任的 YAML。平台、训练入口、授权目录、资源、测量窗口和验收阈值来自本次任务。改变冻结条件需要新建实验。
- `measurement.smoke_updates` 为可运行性检查步数。`warmup_updates` 和 `timed_updates` 分别是预热与计时步数。可用 `measurement.screen` 单独指定短窗口。`pairs` 和 `min_delta_ms` 控制配对次数和最小步时差。
- `budget.max_runs`、`wall_minutes`、`device_hours` 分别按次数、分钟和设备小时限制实验。用 `search.estimate_s` 配置单次预算估计，`search.timeout_s` 表示执行或等待超时。超时后先查看原运行的回执。
- `search.sources` 为只读模块，`search.editable_modules` 为授权编辑的模块副本，`search.patches` 为预先授权的改动。配置项中的 `source` 指向 Python 源文件，`extra_gib` 按全局 rank 顺序提供额外显存上界。生成的 Python 代码需在隔离训练环境里运行。

## 会话工具

| 工具 | 参数与边界 |
|---|---|
| `read_file` | `path` 填快照中 `files` 列出的键。可选任务书为 `task/guide.md`，训练证据包括 `config/`、`trace/`、`history/` 和 `source/` 下的已登记条目 |
| `shell` | 仅可用 `grep '字面量' 文件键` 检索已登记的文件，不支持其他命令 |
| `edit_file` | 仅在授权会话中可用，使用 `draft/模块名`、`old_string` 和 `new_string` 编辑私有副本 |
| `load_skill` | `name` 填 `training-rsi`，返回本 Skill 入口说明 |

## 查询结果

从实验目录的 `task.json`、`facts/cluster.json`、`plans/`、`orders/` 和 `runs/<run_id>/receipt.json` 追查任务、设备、版本、派单与回执。导出目录的 `comparison/summary.md` 和 `comparison/metrics.json` 汇总结果，`history/` 保存记录。仅通过交付验证时才有 `reproduce/`。
