# TrainingRSI 脚本审查

本次覆盖 [scripts 目录](../flagscale_agent/skills/training-rsi/scripts) 全部 27 个 Python 文件。实机任务和操作说明分别见 [H100 四机任务](../tasks/training-rsi/qwen36-h100/README.md)、[昇腾双机任务](../tasks/training-rsi/qwen36-ascend/README.md)和[通用工具说明](../flagscale_agent/skills/training-rsi/references/tools.md)。

## 决策和执行边界

- **主会话负责决策。** 原生 FlagScale-Agent 读取公共与主 Agent 提示词，提出布局，选定数值参考和基线，派发分析，安排试验、选择对照，决定晋升或收尾。没有合格证据时工具返回缺项，后续取舍由主会话完成。
- **原生合同负责派发。** [系统提示词构建](../flagscale_agent/react/prompt_builder.py)按显式角色追加内置方法论。[派发](../flagscale_agent/react/multi_agent/spawn.py)和[恢复](../flagscale_agent/react/multi_agent/resume.py)沿用原生机制。普通子任务不继承父角色。Worker 通过文件指针和 report_result 交付，主会话独立验收。原生会话仍有通用 shell 和文件工具，合同与专用目录无法替代操作系统级隔离。
- **脚本负责验证与执行。** 已移除 search.py、controller.py、agent.py 和 worker.py。每项操作按请求编号写入账本。单次测量或一组明确指定的对照完成后就返回。重复请求复用结果，运行状态未知时保留未决单。交付前校验数值、工作量、稳定对照与复跑依据。
- **确定性策略仅供测试。** [offline.py](../tests/training_rsi/offline.py)和[回放说明](../tests/training_rsi/README.md)位于测试目录。安装包内的 replay 适配器只返回显式指定案例的合成回执。
- **版本切换。** 旧版自动搜索账本由原版本恢复。新建实验通过原生主会话执行，工具命令从 init 开始。缺失环境信息时不得猜测或换编号重提。

## 逐文件记录

| 脚本 | 处理 | 观察和边界 |
|---|---|---|
| [run.py](../flagscale_agent/skills/training-rsi/scripts/run.py) | 保留 | 把命令行参数转交给 cli.main，独立于当前工作目录。 |
| [supervise.py](../flagscale_agent/skills/training-rsi/scripts/supervise.py) | 保留 | 独立收集已登记的昇腾作业，依赖本次工作目录中的 job.json。H100 通过远程节点回执恢复。 |
| [training_rsi/__init__.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/__init__.py) | 保留 | 仅声明包用途，导入时不启动实验。 |
| [training_rsi/cli.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/cli.py) | 保留 | 主会话通过命令操作单项工具。Worker 进程只可查询状态和快照。复跑交付包仍要求来源可信。 |
| [training_rsi/design.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/design.py) | 已改 | 快照只预览部分事件，校验引用时查完整证据，跨设备保留设备号。依赖图回放与显存估计受观测覆盖度限制。组合枚举与候选优先级已移到测试代码。 |
| [training_rsi/hints.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/hints.py) | 已改 | 外部知识模块只接收必要的资源特征、模型与查询范围。移除机器地址、容器名和存储目录，未接入时返回 disabled。 |
| [training_rsi/isolation.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/isolation.py) | 保留 | 约束证据与请求文件路径，拒绝链接越界。独立会话目录由任务书内的原生启动命令设置。 |
| [training_rsi/layouts.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/layouts.py) | 已改 | 取消实机并行布局枚举。保留并行组整除校验、配置渲染、开关依赖和配置摘要。只有合成回放读取指定的候选集合。 |
| [training_rsi/microbench.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/microbench.py) | 已改 | 同一对使用同一份样本的两份副本，交替测量并记录新增峰值。设备张量可能需要自定义复制方法，局部收益仍需整步复测。 |
| [training_rsi/operations.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/operations.py) | 新增 | 一次只执行一项显式请求。配对工具按给定对象和实验窗口交替测量，返回波动与稳定性。冻结、晋升和结束分别核验证据，拒绝自动补跑。 |
| [training_rsi/patches.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/patches.py) | 保留 | 冻结授权模块、生成差异并核对语法和摘要。生成的 Python 仍能执行任意逻辑，需要隔离训练环境。 |
| [training_rsi/records.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/records.py) | 新增 | 读取状态快照、校验证据引用和授权改动，存储方案。记录假设与预测，不决定候选优先级。 |
| [training_rsi/report.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/report.py) | 已改 | 平台标签及 MFU 分母随任务变化。保留对照记录、数值依据与复跑包，交付时检查是否含任务书中的内部资源信息。 |
| [training_rsi/runner.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/runner.py) | 已改 | 按实际设备数计费。下单前核对预算、未决作业和历史回执。预算依赖耗时估计，无法保证精确停在卡时上限。 |
| [training_rsi/state.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/state.py) | 保留 | SQLite 记录不可重复改写的事件，写入工具使用文件锁，文件原子发布。该锁只保护同一实验目录。 |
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

[原生派发测试](../tests/training_rsi/test_dispatch.py)使用实际子进程、WorkerAgent 和本地模拟模型提供方，覆盖角色加载、合同验收及失败恢复。[自主决策测试](../tests/training_rsi/test_autonomy.py)检查显式选择较慢的合格基线、已拒绝请求、预算耗尽、配对恢复以及交付前证据校验。[模拟 H100 流程](../tests/training_rsi/test_h100_flow.py)覆盖完整工具链。真实模型决策、集群网络、硬件计时和实际训练收敛性均未在本次审查中验证。
