# TrainingRSI

TrainingRSI 是 FlagScale-Agent 内置的分布式训练性能优化 Skill。主 Agent 根据任务目标和实测数据选择初始布局、冻结基线、安排优化实验，并复测收益。你只需提供一份 Markdown 任务书，无需指定初始配置。

## 如何启动

1. 参考仓库中的[任务书示例](../../../tasks/training-rsi/)，写明训练任务、可用机器和环境、授权范围、工作量与验收指标。
2. 启动当前版本的 `flagscale-agent`，在新会话中粘贴任务书全文，确保消息首行是 `$training-rsi`。也可以直接指定任务书的绝对路径。

```text
$training-rsi 请读取 /path/to/brief.md，只做只读预检，不提交训练或采样。
```

确认可以使用设备后，在同一会话中授权执行训练和优化。若粘贴的任务书已授权真实训练，预检通过后可能直接提交作业。交互模式沿用当前会话的计划审阅设置。

## 如何分工

主 Agent 按 [标准计划](SKILL.md) 使用原生 Worker 派发机制。框架自动加载主 Agent 和各 Worker 的[角色提示](system_prompts/)。

| Worker | 职责 |
| --- | --- |
| 归因 | 从分布式通信、模型到 Kernel 分层分析整步瓶颈，记录优化点和证据。 |
| 方案设计 | 组合优化点，设计配置或代码改动，预测步时和逐卡显存峰值。 |
| 实验 | 采集 Profile、试跑和复测，核对工作量、数值与性能。 |

各角色通过本轮的 [`search/state.sqlite`](references/state.md) 关联优化点、方案和实验记录。`scripts/` 下的资源、测量、轨迹分析、预测和状态工具可独立调用，搜索方向和停止时机由主 Agent 在任务约束内决定。

## 目录说明

| 路径 | 用途 |
| --- | --- |
| [`SKILL.md`](SKILL.md) | 标准实验流程、Worker 派发和中断恢复 |
| [`agents/`](agents/) | Skill 展示信息和默认启动提示 |
| [`system_prompts/`](system_prompts/) | 公共原则及主 Agent、归因、方案设计、实验四个角色的系统提示 |
| [`references/`](references/) | 工具用法、输入输出和示例 |
| [`scripts/`](scripts/) | 供 Agent 按需调用的独立工具，分为以下五类 |
| [`scripts/resources/`](scripts/resources/) | 探查设备、管理资源互斥锁 |
| [`scripts/measurement/`](scripts/measurement/) | 核对工作量和数值，运行微基准，统计吞吐与 MFU |
| [`scripts/profile/`](scripts/profile/) | 采集和查询轨迹，并行构建跨卡依赖图 |
| [`scripts/prediction/`](scripts/prediction/) | 回放关键路径，估算显存峰值，计算预测误差 |
| [`scripts/state/`](scripts/state/) | 记录并关联优化点、方案和实验，支持版本追溯 |

[工具说明](references/tools.md) · [并行构图与回放](references/parallel-profile.md) · [本地回归测试](../../../tests/training_rsi/README.md)
