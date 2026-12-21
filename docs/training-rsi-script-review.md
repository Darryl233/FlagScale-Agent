# TrainingRSI 脚本审查

本次覆盖 [scripts 目录](../flagscale_agent/skills/training-rsi/scripts) 全部 33 个 Python 文件。实机任务和操作说明分别见 [H100 四机任务](../tasks/training-rsi/qwen36-h100/README.md)、[昇腾双机任务](../tasks/training-rsi/qwen36-ascend/README.md)和[通用工具说明](../flagscale_agent/skills/training-rsi/references/tools.md)。

## 决策和执行边界

- **主会话负责决策。** 原生 FlagScale-Agent 读取公共与主 Agent 提示词，提出布局，选定数值参考和基线，派发分析，安排试验、选择对照，决定晋升或收尾。没有合格证据时工具返回缺项，后续取舍由主会话完成。
- **原生合同负责派发。** [系统提示词构建](../flagscale_agent/react/prompt_builder.py)按显式角色追加内置方法论。[派发](../flagscale_agent/react/multi_agent/spawn.py)和[恢复](../flagscale_agent/react/multi_agent/resume.py)沿用原生机制。普通子任务不继承父角色。Worker 通过文件指针和 report_result 交付，主会话独立验收。原生会话仍有通用 shell 和文件工具，合同与专用目录无法替代操作系统级隔离。
- **脚本负责验证与执行。** 已移除 search.py、controller.py、agent.py 和 worker.py。每项操作按请求编号写入账本。单次测量或一组明确指定的对照完成后就返回。重复请求复用结果，运行状态未知时保留未决单。交付前校验数值、工作量、稳定对照与复跑依据。
- **确定性策略仅供测试。** [offline.py](../tests/training_rsi/offline.py)和[回放说明](../tests/training_rsi/README.md)位于测试目录。安装包内的 replay 适配器只返回显式指定案例的合成回执。
- **版本切换。** 任务书格式升级至版本 2。版本 1 的账本和复跑包使用原版本处理，切换前确认所有旧作业结束。新建实验通过原生主会话执行，工具命令从 init 开始。缺失环境信息时不得猜测或换编号重提。

## 环境和工具的对应关系

型号与算力在任务书中声明。预检时执行适配器调用硬件探针和框架输入校验。训练时框架适配器生成命令与观测文件，执行适配器负责提交和恢复。工具先检查三者的兼容性，缺少相应接口时在联网前拒绝任务。

| 设备接口 | 执行方式 | 框架接口 | 当前支持的作业 |
|---|---|---|---|
| `cuda` | `ssh_docker` | `megatron` | 远程容器内的 torchrun 作业，具体设备型号和节点数由任务书指定 |
| `ascend` | `paired_launcher` | `flagscale` | 主节点与对端按训练 YAML 协作 |
| `simulated` | `replay` | `flagscale` | 仅限合成回执和离线流程测试 |

## 逐文件记录

| 脚本 | 处理 | 观察和边界 |
|---|---|---|
| [run.py](../flagscale_agent/skills/training-rsi/scripts/run.py) | 保留 | 把命令行参数转交给 cli.main，独立于当前工作目录。 |
| [supervise.py](../flagscale_agent/skills/training-rsi/scripts/supervise.py) | 保留 | 独立收集使用本地监管进程的作业，依赖本次工作目录中的 job.json。远端作业通过节点回执恢复。 |
| [training_rsi/__init__.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/__init__.py) | 保留 | 仅声明包用途，导入时不启动实验。 |
| [training_rsi/cli.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/cli.py) | 保留 | 主会话通过命令操作单项工具。Worker 进程只可查询状态和快照。复跑交付包仍要求来源可信。 |
| [training_rsi/design.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/design.py) | 已改 | 快照只预览部分事件，校验引用时查完整证据，跨设备保留设备号。依赖图回放与显存估计受观测覆盖度限制。组合枚举与候选优先级已移到测试代码。 |
| [training_rsi/environment.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/environment.py) | 新增 | 分别选择硬件、执行和框架实现，校验启动协议，计算独立于工作量的环境摘要。只允许随包发布的适配器。 |
| [training_rsi/hints.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/hints.py) | 已改 | 外部知识模块只接收必要的资源特征、模型与查询范围。移除机器地址、容器名和存储目录，未接入时返回 disabled。 |
| [training_rsi/isolation.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/isolation.py) | 保留 | 约束证据与请求文件路径，拒绝链接越界。独立会话目录由任务书内的原生启动命令设置。 |
| [training_rsi/layouts.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/layouts.py) | 已改 | 取消实机并行布局枚举。保留并行组整除校验、公共配置渲染和摘要。将执行选项与开关依赖交给框架适配器。只有合成回放读取指定的候选集合。 |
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
| [training_rsi/adapters/ascend.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/ascend.py) | 新增 | 声明 NPU 接口，解析性能采样，按设备和训练步聚合热点，检查步号覆盖。双机协议依赖外部核对型号和资源。 |
| [training_rsi/adapters/cuda.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/cuda.py) | 新增 | 按任务要求核对型号、显存、空闲状态、驱动、互联与允许的设备挂载。校验设备相关环境变量。 |
| [training_rsi/adapters/cuda_observe.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/cuda_observe.py) | 新增 | 在训练进程内观测 CUDA 设备 UUID、内存、同步时间及 Kernel 热点。采样数据仅用于诊断。 |
| [training_rsi/adapters/flagscale.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/flagscale.py) | 新增 | 解析训练模板并应用配置变更，准备观测文件，重建样本顺序，核对各 rank 的实际生效参数和数值结果。 |
| [training_rsi/adapters/megatron.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/megatron.py) | 新增 | 按受支持的 BF16 文本训练入口生成命令和采集目标，校验框架开关与依赖，合并各节点的训练回执。 |
| [training_rsi/adapters/megatron_inputs.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/megatron_inputs.py) | 新增 | 只读检查训练入口、混合清单、分词器和模型。大语料文件核对大小与修改时间，未做全量内容哈希。 |
| [training_rsi/adapters/megatron_observe.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/megatron_observe.py) | 新增 | 校验训练入口、补丁和实际生效参数，记录初态、样本掩码和采样归属。设备计时交给部署的观测器。 |
| [training_rsi/adapters/paired_launcher.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/paired_launcher.py) | 新增 | 用双机启动器检查主机和对端，分发框架文件，采集回执和性能数据。按实际设备数计算卡时。 |
| [training_rsi/adapters/remote_node.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/remote_node.py) | 新增 | 在容器内核对工作目录、部署摘要和请求凭据，按任务规模启动 torchrun，记录子进程退出和节点回执。 |
| [training_rsi/adapters/resource_pool.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/resource_pool.py) | 新增 | 检查存储授权、容器和路由，调用设备探针，冻结整机组并按 UUID 互斥。本机锁无法替代集群调度器。 |
| [training_rsi/adapters/simulated.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/simulated.py) | 新增 | 仅允许合成设备搭配离线回放。 |
| [training_rsi/adapters/ssh_docker.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/ssh_docker.py) | 新增 | 经 SSH 和 Docker 提交、恢复与收集回执。输入检查与训练命令由框架适配器提供。无法确认终态时保留未决单。 |
| [training_rsi/adapters/observe.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/observe.py) | 已改 | 记录真实加载的模块摘要，对带补丁的采样也验证各 rank。超出可观测数据管线时需由训练校验器提供样本标识。 |
| [training_rsi/adapters/replay.py](../flagscale_agent/skills/training-rsi/scripts/training_rsi/adapters/replay.py) | 已改 | 只匹配显式合成数据，优先更具体的条件。同等具体的多个匹配项直接报错，避免案例顺序影响结果。 |

## 验证范围

[原生派发测试](../tests/training_rsi/test_dispatch.py)使用实际子进程、WorkerAgent 和本地模拟模型提供方，覆盖角色加载、合同验收及失败恢复。[自主决策测试](../tests/training_rsi/test_autonomy.py)检查显式选择较慢的合格基线、已拒绝请求、预算耗尽、配对恢复以及交付前证据校验。[模拟远程训练](../tests/training_rsi/test_remote_flow.py)使用不同任务声明验证 H100 和 H200 的基线、试跑、MFU 及复跑。[资源探测测试](../tests/training_rsi/test_resource_pool.py)验证型号、容量、锁与拓扑。[断线恢复测试](../tests/training_rsi/test_ssh_docker.py)验证设备绑定与防重提。真实模型决策、集群网络、硬件计时和实际训练收敛性均未在本次审查中验证。
