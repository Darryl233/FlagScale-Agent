---
name: training-rsi
description: 用 TrainingRSI 在固定集群上优化 FlagScale/Megatron 分布式训练。适用于并行布局初筛、多 rank 性能归因、跨层方案组合、数值校验、稳态提速复测和中断后继续搜索。
---

# TrainingRSI

使用本次指定的外部任务书与机器可读 YAML 作为实验输入。任务书定义训练语义、运行环境、授权资源和验收条件。仅要求分析日志或评审方案时，使用用户指定的材料，无需启动训练。

## 执行入口

按[通用工具说明](references/tools.md)执行任务。仓库中的 Skill 根目录为 `flagscale_agent/skills/training-rsi`。已安装版本可用 `python -c 'from pathlib import Path; import flagscale_agent.skills as s; print(Path(s.__file__).parent / "training-rsi")'` 定位。

- 新实验只使用本次指定的输入与授权目录。根据任务书确认环境和资源，执行适用的预检。通过统一入口提交，避免外层会话另开训练队列。
- 已有实验先查状态，按原目录恢复。不得重提状态未知的作业。缺少资源或输入时说明缺项，不擅自替换模型、数据或设备。
- 导出结果，并说明已验证的收益、数值误差、设备成本及限制。模拟数据明确标注为模拟。

## 角色

每个会话的 system 消息由[公共规则](system_prompts/common.md)和当前角色提示词组成。

[主 Agent](system_prompts/coordinator.md) · [归因 Worker](system_prompts/attribution.md) · [方案设计 Worker](system_prompts/design.md) · [实验 Worker](system_prompts/experiment.md)

user 消息只传本轮工作单和状态快照。工具说明和任务书正文按需读取。
