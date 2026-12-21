---
name: training-rsi
description: 用 TrainingRSI 在固定集群上优化 FlagScale/Megatron 分布式训练。适用于并行布局初筛、多 rank 性能归因、跨层方案组合、数值校验、稳态提速复测和中断后继续搜索。
---

# TrainingRSI

从用户给定的训练任务和设备范围开始，交付能独立复跑的训练方案及相对实测基线的证据。仅要求分析日志或评审方案时，使用用户指定的材料，不启动训练。

## 选择任务入口

从 Skill 根目录执行命令。仓库路径为 `flagscale_agent/skills/training-rsi`。已安装版本可用 `python -c 'from pathlib import Path; import flagscale_agent.skills as s; print(Path(s.__file__).parent / "training-rsi")'` 定位。

| 任务 | 输入 | 操作指南 |
|---|---|---|
| Mac 调度四机 H100 | [任务书](examples/qwen36-35b-a3b-h100-32k.md)、[任务定义](examples/h100_ssh.yaml) | [隔离环境、授权目录、选机预检与 SSH 作业恢复](references/h100.md) |
| 昇腾双机 | [任务模板](examples/ascend_pair.yaml) | [训练入口、采样和输入清单](references/experiments.md) |
| 本地合成回放 | [回放样例](examples/task.yaml) | [离线验证和交付包检查](references/experiments.md) |

H100 冷启动仅使用本轮任务及授权输入。外层会话负责调用 Skill 入口和转达状态，不自行读取历史实验、执行 SSH 或另开训练队列。首次运行前按对应平台指南核对环境。沿用 FlagScale-Agent 的模型配置，也可用 `--agent openai` 或 `--agent anthropic` 指定服务。角色快照和选取的证据会发送给该服务。`--offline` 仅用于合成回放。

## 角色上下文

每个角色的 system 消息由[公共规则](system_prompts/common.md)及以下一份角色提示词组成。角色的职责、工作方法、协作方式和返回格式都在对应文件中。

[主 Agent](system_prompts/coordinator.md) · [归因 Worker](system_prompts/attribution.md) · [方案设计 Worker](system_prompts/design.md) · [实验 Worker](system_prompts/experiment.md)

user 消息只包含本轮工作单和状态快照。平台指南的文件键列在 `files` 中，需要时使用 `read_file` 读取。

## 已有实验与交付

- 已有实验先运行 `python scripts/run.py status "$root/search"`。中断后用 `python scripts/run.py resume "$root/search"` 继续原单。状态未知时按平台指南核实回执，禁止重复提交。
- 完成后运行 `python scripts/run.py export "$root/search" --out "$root/delivery"`。查看 `comparison/summary.md`、`comparison/metrics.json` 和 `history/`，说明结论、成本和阻塞项。标明模拟结果。
- 仅在交付包中存在 `reproduce/` 且获授权启动训练时，按对应指南独立复跑。
