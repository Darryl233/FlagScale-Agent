# TrainingRSI 脚本审查

审查覆盖 [scripts 目录](../flagscale_agent/skills/training-rsi/scripts) 全部 30 个 Python 文件，其中 20 个有改动。检查范围包括实验参数归属、Agent 决策权、任务隔离、回执真实性与中断恢复。

## 主要结论

1. **实验输入已外置。** [H100 四机任务](../tasks/training-rsi/qwen36-h100/README.md)和[昇腾双机任务](../tasks/training-rsi/qwen36-ascend/README.md)各有一份 task.yaml 和 README.md。[合成回放](../tests/training_rsi/README.md)归测试目录。Skill 中的 [references](../flagscale_agent/skills/training-rsi/references/tools.md) 仅保留通用工具说明。实机任务不带初始布局。
2. **决策与工具还有混合。** 主 Agent 提出布局、选择调查方向、派发 Worker 和请求收尾。当前它发出 `baseline` 后，`search.py` 会按测量值选择方案并处理平局。候选的配对与晋升、预算到限时的收尾仍有固定流程。若继续拆分，优先将基线选择改为 Agent 提交方案编号和依据，脚本返回可比性、波动与资格校验结果。随后拆出配对和交付操作。数值、授权、资源互斥及防重复提交应始终由工具强制校验。
3. **恢复需要原始上下文。** 新 H100 实验要在 Mac 上单独设置 `TRAINING_RSI_STORAGE_ROOT`，授权值见对应任务书。旧实验若缺少新版本所需的拓扑或入口字段，应使用创建该实验的版本查询和恢复。禁止猜测原任务字段或重提状态未知的作业。

## 逐文件记录

| 脚本 | 处理 | 观察和边界 |
|---|---|---|
| [run.py](../flagscale_agent/skills/training-rsi/scripts/run.py) | 保留 | 把命令行参数转交给 cli.main，独立于当前工作目录。 |
| [worker.py](../flagscale_agent/skills/training-rsi/scripts/worker.py) | 保留 | 只接收父会话提供的派单入口，角色与证据权限由 agent.py 校验。 |
| [supervise.py](../flagscale_agent/skills/training-rsi/scripts/supervise.py) | 保留 | 独立收集已登记的昇腾作业，依赖本次工作目录中的 job.json。H100 通过远程节点回执恢复。 |
| [training_rsi/__init__.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/__init__.py) | 保留 | 仅声明包用途，导入时不启动实验。 |
| [training_rsi/agent.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/agent.py) | 已改，含编排 | 仅拼接公共与当前角色提示词。通用工具说明和指定任务书通过文件键按需读取。仍有 WorkerAgent 封装、派单、重试和结果回收，迁移到原生会话时需保留证据权限和派单去重。 |
| [training_rsi/cli.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/cli.py) | 保留 | 区分预检、启动、恢复、导出和独立复跑。复跑核对摘要与训练配置一致性，仍要求交付包来源可信。 |
| [training_rsi/controller.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/controller.py) | 已改，含策略 | 缓存命中也检查 H100 存储授权。试跑、配对复测、判定胜出与最终回退仍由代码串联。建议独立返回各组比较结果，由主 Agent 选择下一项实验。 |
| [training_rsi/design.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/design.py) | 已改 | 快照只预览部分事件，校验引用时查完整证据，跨设备保留设备号。依赖图回放与显存估计受观测覆盖度限制。自动组合 compose 仅由离线回放调用。 |
| [training_rsi/hints.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/hints.py) | 已改 | 外部知识模块只接收必要的资源特征、模型与查询范围。移除机器地址、容器名和存储目录，未接入时返回 disabled。 |
| [training_rsi/isolation.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/isolation.py) | 保留 | 为本轮分开会话、账本、临时目录，拒绝链接越界。隔离范围限于本机实验上下文，无法隔离外层对话、模型服务或远端进程。 |
| [training_rsi/layouts.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/layouts.py) | 已改 | 取消实机并行布局枚举。保留并行组整除校验、配置渲染、开关依赖和配置摘要。只有合成回放读取指定的候选集合。 |
| [training_rsi/microbench.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/microbench.py) | 已改 | 同一对使用同一份样本的两份副本，交替测量并记录新增峰值。设备张量可能需要自定义复制方法，局部收益仍需整步复测。 |
| [training_rsi/offline.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/offline.py) | 仅离线，含策略 | 包含固定筛选、机会组合和队列策略。受 --offline 和 replay 两个条件限制。若收紧 Skill 到纯工具，可将回归驱动移入测试目录。 |
| [training_rsi/patches.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/patches.py) | 保留 | 冻结授权模块、生成差异并核对语法和摘要。生成的 Python 仍能执行任意逻辑，需要隔离训练环境。 |
| [training_rsi/report.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/report.py) | 已改 | 平台标签及 MFU 分母随任务变化。保留对照记录、数值依据与复跑包，交付时检查是否含任务书中的内部资源信息。 |
| [training_rsi/runner.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/runner.py) | 已改 | 按实际设备数计费。下单前核对预算、未决作业和历史回执。预算依赖耗时估计，无法保证精确停在卡时上限。 |
| [training_rsi/search.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/search.py) | 已改，含策略 | 实机初筛要求主 Agent 明确给出六个布局参数。仅发布当前任务冻结的说明，拒绝被改写的文本证据。基线排序、接近平局的复测、候选晋升和上限收尾仍由代码处理。 |
| [training_rsi/state.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/state.py) | 保留 | SQLite 记录不可重复改写的事件，控制器使用文件锁，文件原子发布。该锁只保护同一实验目录。 |
| [training_rsi/task.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/task.py) | 已改 | 从任务解析设备规模、训练入口、测量窗口与验收条件。仅冻结显式指定的同目录 Markdown，拒绝路径穿越及软硬链接。实机任务禁止预设布局。 |
| [training_rsi/verify.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/verify.py) | 已改 | 按本次任务的步数和峰值算力核验窗口、吞吐与 MFU。保留逐步工作量、精度、逐卡容量和配对噪声检查。 |
| [training_rsi/adapters/__init__.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/__init__.py) | 保留 | 导入包时不加载硬件栈，离线测试可以独立运行。 |
| [training_rsi/adapters/ascend_pair.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/ascend_pair.py) | 已改 | 保留双机启动器协议，按实际规模分配 rank 和计算卡时。自定义检查步数显式传递，补充证据无法覆盖实测摘要，取消自动注入的重算建议。 |
| [training_rsi/adapters/h100_node.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/h100_node.py) | 已改 | 按任务校验输入源、模型字段与每机进程数，检查工作目录归属和节点回执。语料大文件仅用大小、修改时间等元信息检查，未做全量内容哈希。 |
| [training_rsi/adapters/h100_observe.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/h100_observe.py) | 已改 | 从受限模块名定位镜像内训练入口，校验路径和补丁边界。依赖 Megatron 训练钩子、可观察批次与设备 UUID，跨分片的初态一致性仍需额外证据。 |
| [training_rsi/adapters/h100_pool.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/h100_pool.py) | 已改 | 按任务推导整组机器数，独立校验环境变量授权的存储根目录。GPU 锁只在同一提交用户的本机锁库内生效，路由探测无法证明实际带宽。 |
| [training_rsi/adapters/h100_ssh.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/h100_ssh.py) | 已改 | 从绑定组生成主机清单与节点请求，恢复时重查路径、容器、设备和运行凭据。回执不全时保留未决状态，避免重复提交。 |
| [training_rsi/adapters/h100_training.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/h100_training.py) | 已改 | 训练入口、模型、数据和更新参数来自外部任务。保留受支持参数校验、命令构造及多卡回执合并。当前限于支持的 BF16 文本训练入口和数据管线。 |
| [training_rsi/adapters/observe.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/observe.py) | 已改 | 记录真实加载的模块摘要，对带补丁的采样也验证各 rank。超出可观测数据管线时需由训练校验器提供样本标识。 |
| [training_rsi/adapters/profile.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/profile.py) | 已改 | 按设备、训练步聚合热点，检查有步号时的覆盖和连续性。缺失步号时明确标记未验证。 |
| [training_rsi/adapters/replay.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/replay.py) | 已改 | 只匹配显式合成数据，优先更具体的条件。同等具体的多个匹配项直接报错，避免案例顺序影响结果。 |

## 验证范围

[边界测试](../tests/training_rsi/test_task_boundary.py)检查内置实验残留、任务书冻结与越界、可变资源和测量参数、证据引用及回放歧义。其余测试覆盖角色派单、隔离、配置、补丁、模拟远端回执、预算与恢复。真实容器、集群网络、硬件计时和实际训练收敛性均未在本次审查中验证。
