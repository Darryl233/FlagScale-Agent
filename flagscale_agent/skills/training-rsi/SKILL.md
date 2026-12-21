---
name: training-rsi
description: 按外部任务书指定的硬件、执行方式和训练框架，用 TrainingRSI 优化分布式训练。适用于并行布局初筛、多 rank 性能归因、跨层方案组合、数值校验、稳态提速复测和中断后继续搜索。
---

# TrainingRSI

当前 FlagScale-Agent 主会话直接负责搜索。只使用用户指定的外部任务书、机器可读 YAML 和本轮实验目录。仅分析或评审时无需启动训练。真实训练先核实授权、预算和输入，核对任务书的 `hardware`、`cluster`、`execution` 与 `framework`，执行适用的预检。缺少资源或输入时报告缺项，不擅自替换模型、数据或设备。

## 会话与角色

启动原生主会话时用 `FLAGSCALE_SKILL_ROLE=training-rsi/coordinator`。原生框架会在系统消息中追加[公共方法](system_prompts/common.md)和[主 Agent 方法](system_prompts/coordinator.md)。如果在已有会话中手动加载本 Skill，角色文件不会自动注入已建好的系统消息。此时按身份读取公共文件与对应方法，遵守当前会话边界。要求独立冷启动的任务必须从任务书指定的新环境发起。

主 Agent 用原生 `spawn_worker` 或 `dispatch_many` 派发工作。在每份合同的 `constraints.skill_role` 中指定一个内置角色，子进程只加载自己的角色。Worker 遵循父合同，提交产物并调用 `report_result`。不要再创建协调会话。

| 工作 | 合同的 skill_role |
|---|---|
| [归因](system_prompts/attribution.md) | `training-rsi/attribution` |
| [方案设计](system_prompts/design.md) | `training-rsi/design` |
| [实验设计与回执分析](system_prompts/experiment.md) | `training-rsi/experiment` |

## 使用工具

先读[通用工具说明](references/tools.md)。命令入口为本 Skill 的 `scripts/run.py`。安装路径可用 `python -c 'from pathlib import Path; import flagscale_agent.skills as s; print(Path(s.__file__).parent / "training-rsi")'` 定位。

- 新任务由主 Agent 用 `init` 冻结输入和绑定资源。已有目录先查 `status`，必要时 `resume` 原请求。用 `snapshot` 获取本轮证据和未决事项，按需读取其中的任务书。
- 主 Agent 自主安排下一项工作。可并行派发相互独立的分析，按原生合同验收结果。只有主 Agent 在审查后用 `apply` 提交明确的一项操作。真实测量通过工具串行提交，不另开远端训练队列。
- 冻结基线、接受候选、选择对照和交付均由主 Agent 明确指定。每次操作后检查返回值和状态，处理未决项，继续决策直到完成或有确切阻塞。禁止把启动成功或稳定对照直接当作交付。
- 结束后用 `export` 导出并报告实测收益、数值误差、设备成本及限制。模拟数据明确标注为模拟。
