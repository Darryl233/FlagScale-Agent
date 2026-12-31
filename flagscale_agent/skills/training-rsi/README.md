# TrainingRSI

TrainingRSI 是 FlagScale-Agent 内置的分布式训练性能优化 Skill。主 Agent 根据任务目标和实测数据选择初始布局、冻结基线、安排优化实验，并复测收益。你只需提供一份 Markdown 任务书，无需指定初始配置。

## 如何启动

1. 参考仓库中的[任务书示例](../../../tasks/training-rsi/)，写明训练任务、可用机器和环境、授权范围、工作量与验收指标。
2. 启动当前版本的 `flagscale-agent`，在新会话中粘贴任务书全文，确保消息首行是 `$training-rsi`。也可以直接指定任务书的绝对路径。

```text
$training-rsi 请读取 /path/to/brief.md，只做只读预检，不提交训练或采样。
```

确认可以使用设备后，在同一会话中授权执行训练和优化。若粘贴的任务书已授权真实训练，预检通过后可能直接提交作业。专用模式不再追加通用计划审阅。用户仅要求预检或评审时不得提交。

## 选择可用的知识来源

默认不开放内置知识库或公开网络。对任务书允许的来源，可在本轮启动命令中按需选择。下面的示例开放 FlagScale-Agent 内置知识库和公开搜索。

```bash
FLAGSCALE_TRAINING_SOURCES=load_knowledge,web_search flagscale-agent
```

仅使用内置知识时只填 `load_knowledge`。另获准打开公开网页时可追加 `,web_fetch`。已有专家快照可独立设置 `FLAGSCALE_TRAINING_KNOWLEDGE` 为本轮授权的 JSON 文件绝对路径，每项包含 `source`、`scope` 和 `claim`，顶层是数组。未提供快照时不注册 `training_knowledge`。

配置按启动进程传给本轮主 Agent 和原生 Worker，恢复时沿用同一组授权。只识别上述来源名，`FLAGSCALE_AGENT_DISABLED_TOOLS` 的禁用设置仍然有效。工具列表不改变任务书和委托的权限，也不隔离 Shell 网络。禁止访问外部资料的任务应使用原来的冷启动命令。

## 研究决策和独立复核

主 Agent 在原会话内处理研究决策。首次测量、候选首次反馈、失败反例、轨迹分析和 Worker 回报等事件会带回相关判断和行动回执。用 `research(action="decisions")` 查看当前问题、历次承诺、实际委托或提交、已回传的证据和复核意见。没有绑定来源的工作不自动算作某个问题的进展。

启用受支持的内置模型连接时，主 Agent 在关键测量、优化点、Profile、基线声明和最终完成声明等时机可请求独立复核。这会产生额外的模型调用。观察者沿用当前模型连接，使用单独的上下文，只看任务条款片段、本轮登记的证据摘要、待审声明和已有决定。它没有工具权限。长任务书的条款会截取，观察者可能漏报或误判，主 Agent 仍需回看原任务。

对基线或完成声明有具体异议时，本次返回 `committed=false`，主 Agent 自主决定补证、调整结论或维持，同一证据下不重复打断。暂停、停止与资源释放不等待研究复核。复核超时、不可用或输出无效时记入账本，原有数值与安全校验继续生效。启动前设置 `FLAGSCALE_TRAINING_OBSERVER=0` 可关闭独立模型调用，保留研究事件与证据关联。

## 如何分工

主 Agent 按[操作指南](SKILL.md)使用原生 Worker 派发机制。框架自动加载主 Agent 和各 Worker 的[角色提示](system_prompts/)。主 Agent 收到完整操作指南，Worker 收到其中的“TrainingRSI 工具速查”和“共享搜索与取证”。第一次模型请求即包含原生动作、脚本名及用途。需要接口时直接用模块名查询，例如 `research(action="helpers", module="megatron_arguments")`。这部分作为独立的 Skill 消息固定在上下文中，角色方法论留在系统提示中。派发和主会话交付章节只供主 Agent 使用，Worker 的权限来自本次委托。

| 角色 | 职责 |
| --- | --- |
| 主 Agent coordinator | 选择研究方向、权衡跨问题组合和资源代价、安排实测与复验，决定采用或继续探索。 |
| 问题研究 researcher | 持续负责一个问题的分层归因、方案设计、实现、复验及预测校正。多条研究线的交互也可作为独立问题。 |
| 实验 experiment | 采集 Profile、试跑和复测，核对工作量、数值与性能。 |

[原生工具](references/native.md)用于共享状态、实验提交、测量、Profile 和正式报告。首次任务可显式[启用问题研究](references/native.md)。主 Agent 选择研究方向，Worker 用结构化回执交付。模型层按 [Block 模板](research_scopes/model.yaml) 划分单元。追问和按候选版本订阅的实测都交回原 Researcher 会话。每轮重新确定权限、输出和验收。各角色通过本轮的 [`search/state.sqlite`](references/state.md) 关联优化点、方案和实验记录。`scripts/` 下的资源、测量、轨迹分析、预测、状态和报告工具可独立调用，搜索方向和停止时机由主 Agent 在任务约束内决定。

## 目录说明

| 路径 | 用途 |
| --- | --- |
| [`SKILL.md`](SKILL.md) | 标准实验流程、Worker 派发和中断恢复 |
| [`agents/`](agents/) | Skill 展示信息和默认启动提示 |
| [`system_prompts/`](system_prompts/) | 公共原则及主 Agent、问题研究、实验三个角色的系统提示 |
| [`references/`](references/) | 工具用法、输入输出和示例 |
| [`scripts/`](scripts/) | 供 Agent 按需调用的独立工具，分为以下六类 |
| [`scripts/resources/`](scripts/resources/) | 探查设备、管理资源互斥锁 |
| [`scripts/measurement/`](scripts/measurement/) | 核对工作量和数值，运行微基准，统计吞吐与 MFU |
| [`scripts/profile/`](scripts/profile/) | 用 [profile_step](references/parallel-profile.md) 采集、构图和回放一次更新，按需查询跨卡依赖 |
| [`scripts/prediction/`](scripts/prediction/) | 回放关键路径，估算显存峰值，计算预测误差 |
| [`scripts/reporting/`](scripts/reporting/) | 从已核验的结果快照生成交付表格 |
| [`scripts/state/`](scripts/state/) | 记录并关联优化点、方案和实验，支持版本追溯 |

[工具说明](references/tools.md) · [并行构图与回放](references/parallel-profile.md) · [本地回归测试](../../../tests/training_rsi/README.md)
