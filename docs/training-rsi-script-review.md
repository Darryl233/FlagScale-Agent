# TrainingRSI 脚本与职责

> 本文记录早期角色和脚本设计。当前分支请参阅[容器部署](training-rsi-container.md)和 [TrainingRSI Skill](../flagscale_agent/skills/training-rsi/SKILL.md)。

执行主体是 FlagScale-Agent。用户提供一份 Markdown 任务书，主会话直接阅读，用原生计划、Shell、文件和 Worker 工具推进实验。三类 Worker 通过本轮结构化状态共享证据。每个工具可独立调用。现有任务书包括 [HLE 纯文本吞吐](../tasks/training-rsi/qwen36-hle-throughput/README.md)、[多源长序列](../tasks/training-rsi/qwen36-h100/README.md)和[昇腾双机](../tasks/training-rsi/qwen36-ascend/README.md)。

| 位置 | 职责 |
|---|---|
| [SKILL.md](../flagscale_agent/skills/training-rsi/SKILL.md) | 标准计划、原生派发、共享记录和中断恢复。主 Agent 按现场情况回访或调整阶段。 |
| [system_prompts](../flagscale_agent/skills/training-rsi/system_prompts) | 公共原则和主 Agent、归因、方案设计、实验四个角色的方法论。 |
| [references/tools.md](../flagscale_agent/skills/training-rsi/references/tools.md) | 独立命令与函数示例、输入单位及适用边界。 |
| [scripts](../flagscale_agent/skills/training-rsi/scripts) | 可单文件复制的工具。各自接收局部数据，无跨文件依赖、候选白名单、任务解析或实验调度。 |

## 共享搜索状态

原设计第 2.6 节规定了三类记录的分工。主 Agent 每轮读取同一修订的快照，组织以下工作。记录接口见[共享状态工具说明](../flagscale_agent/skills/training-rsi/references/state.md)，采集、回放与误差计算见[轨迹分析说明](../flagscale_agent/skills/training-rsi/references/profile.md)和[依赖图说明](../flagscale_agent/skills/training-rsi/references/dependencies.md)。

| 写入人 | 负责的数据 | 如何追溯 |
|---|---|---|
| 归因 Worker | 优化点、假设、反例 | 回溯到原起点、运行、采集范围和具体事件 |
| 方案设计 Worker | 候选、父版本、组合、排序理由、预测、校正 | 从任一优化点反查试过的组合，按版本区分事前预测和事后修订 |
| 实验 Worker | 独立运行、命令、实际条件、回执、指标与失败原因 | 精确引用派发时的方案和预测，关联对照与重试 |
| 主 Agent | 初始布局、数值参考、冻结基线、当前最佳与决策 | 保存决策时的快照修订、取舍依据和 Worker 返回的版本 |

记录工具仅校验存储格式、版本和引用。上述分工、字段与队列次序由 Agent 维护。主机本地 SQLite 的独占创建、原子批写、冲突检测和写入去重只覆盖记录操作。训练是否提交或结束仍以原作业回执为准。Worker 缺少共享写权限时交回记录文件由主 Agent 代写。数据库权限依赖操作系统和原生合同。

## 每个工具能做什么

| 文件 | 实际输入和输出 |
|---|---|
| [measurement/batch_identity.py](../flagscale_agent/skills/training-rsi/scripts/measurement/batch_identity.py) | 计算 CPU 样本与掩码摘要，在连续微批分发条件下合并 DP 分片。 |
| [measurement/compare_updates.py](../flagscale_agent/skills/training-rsi/scripts/measurement/compare_updates.py) | 核对更新序号、跳步、调用者指定的身份字段和数值容差。 |
| [measurement/megatron_steps.py](../flagscale_agent/skills/training-rsi/scripts/measurement/megatron_steps.py) | 从逐步日志提取已有的测量字段。 |
| [measurement/microbench.py](../flagscale_agent/skills/training-rsi/scripts/measurement/microbench.py) | 在相同输入下交替测量两个可调用对象，返回原始耗时、工作区与中位数。 |
| [measurement/paired_stats.py](../flagscale_agent/skills/training-rsi/scripts/measurement/paired_stats.py) | 保留实际测量顺序，计算逐对步时差、两组极差和等工作量吞吐增幅。 |
| [measurement/performance.py](../flagscale_agent/skills/training-rsi/scripts/measurement/performance.py) | 统计指定窗口的平均步时、波动、有效吞吐和 MFU。 |
| [prediction/critical_path.py](../flagscale_agent/skills/training-rsi/scripts/prediction/critical_path.py) | 回放事件图与候选图，计算最长路径、预计节省量和父图回放误差。 |
| [prediction/live_memory.py](../flagscale_agent/skills/training-rsi/scripts/prediction/live_memory.py) | 计算每卡同时存活量，比较两份生命周期记录的峰值变化和剩余容量。 |
| [prediction/residuals.py](../flagscale_agent/skills/training-rsi/scripts/prediction/residuals.py) | 对齐同名指标和逐卡实测值，计算带符号残差与绝对误差，列出缺失项。 |
| [profile/cuda_observe.py](../flagscale_agent/skills/training-rsi/scripts/profile/cuda_observe.py) | 采集调用方指定的 PyTorch CUDA 调用，导出 Chrome Trace，读取设备与显存信息。 |
| [profile/trace_markers.py](../flagscale_agent/skills/training-rsi/scripts/profile/trace_markers.py) | 采集 PyTorch 时间线和执行记录，按需携带实际观测的标记。 |
| [profile/launch_dependencies.py](../flagscale_agent/skills/training-rsi/scripts/profile/launch_dependencies.py) | 用唯一发射相关号连接主机和设备，区分提交开始与完成。 |
| [profile/stream_dependencies.py](../flagscale_agent/skills/training-rsi/scripts/profile/stream_dependencies.py) | 匹配事件记录和流等待，定位信号生产者与消费者。 |
| [profile/collective_dependencies.py](../flagscale_agent/skills/training-rsi/scripts/profile/collective_dependencies.py) | 按通信组、序号、成员和实际数据贡献匹配跨卡集合通信。 |
| [profile/pipeline_dependencies.py](../flagscale_agent/skills/training-rsi/scripts/profile/pipeline_dependencies.py) | 按方向、微批、端点和消息标识匹配发送与接收。 |
| [profile/tensor_dependencies.py](../flagscale_agent/skills/training-rsi/scripts/profile/tensor_dependencies.py) | 通过执行记录或显式张量版本提取读写与覆盖依赖。 |
| [profile/dependency_graph.py](../flagscale_agent/skills/training-rsi/scripts/profile/dependency_graph.py) | 合并带证据的关系，检查来源、缺失项、矛盾和环，按终点生成回放图。 |
| [profile/parallel_graph.py](../flagscale_agent/skills/training-rsi/scripts/profile/parallel_graph.py) | 分进程生成紧凑图、事件索引和双向依赖索引，保留原始证据及覆盖缺口。 |
| [prediction/parallel_replay.cpp](../flagscale_agent/skills/training-rsi/scripts/prediction/parallel_replay.cpp) | 并发读取分片，在整图以整数纳秒计算关键路径、工作余量和指定的反事实。 |
| [profile/profile_query.py](../flagscale_agent/skills/training-rsi/scripts/profile/profile_query.py) | 按 Agent 提供的条件查询事件、分组、依赖邻居和缺口，支持路径和回放时间过滤。参见[调用说明](../flagscale_agent/skills/training-rsi/references/parallel-profile.md)。 |
| [profile/trace_events.py](../flagscale_agent/skills/training-rsi/scripts/profile/trace_events.py) | 读取 Chrome 完整事件或昇腾 kernel_details.csv，保留时间戳，按显式声明提取同流依赖。 |
| [profile/trace_summary.py](../flagscale_agent/skills/training-rsi/scripts/profile/trace_summary.py) | 分别统计各采集、rank、设备、步的累计时间、区间并集、空隙与热点。 |
| [resources/device_lease.py](../flagscale_agent/skills/training-rsi/scripts/resources/device_lease.py) | 原子申请、查询、释放调用者给定的设备组，兼容同一用户原有的设备锁库。 |
| [resources/probe_devices.py](../flagscale_agent/skills/training-rsi/scripts/resources/probe_devices.py) | 按选项查询单机设备、端口、容器信息，保留查询失败的原因。选机由 Agent 完成。 |
| [state/links.py](../flagscale_agent/skills/training-rsi/scripts/state/links.py) | 查上游依据、下游引用和直接共用的证据，返回引用的确切版本。 |
| [state/records.py](../flagscale_agent/skills/training-rsi/scripts/state/records.py) | 独占创建本轮数据库，按任务和记录版本原子追加，读取历史或指定修订的快照。 |

## 旧文件如何处理

下表覆盖原脚本目录的 33 个文件。适配器文件省略原先的目录前缀。

| 原文件 | 现有做法 |
|---|---|
| `run.py`、`cli.py`、两层 `__init__.py` | 取消第二个程序入口和专用包。直接运行 `flagscale-agent`。 |
| `task.py`、`environment.py`、`isolation.py` | 取消强制任务格式和环境注册表。任务书写明授权和部署条件，独立启动命令隔离默认会话、任务目录和记忆。实际访问控制取决于系统权限。 |
| `operations.py`、`runner.py`、`supervise.py` | 取消实验动作协议与专用调度。Agent 用环境原生命令提交并跟踪作业。 |
| `records.py`、`state.py`、`report.py` | 保留通用版本存储、快照、关联查询与历史导出，去掉绑定实验动作的状态机和自动晋升约束。 |
| `layouts.py`、`hints.py`、`patches.py` | 取消布局枚举、修改白名单和补丁注册要求。在用户授权内自由设计并验证改动。 |
| `design.py`、`verify.py`、`microbench.py` | 提取图计算、内存、数值、性能与局部计时。可行性、优先级、基线与停止决定交给 Agent。 |
| `resource_pool.py`、`remote_node.py`、`ssh_docker.py`、`paired_launcher.py` | 保留独立探查与互斥。SSH、容器、调度器及双机启动器由 Agent 按任务环境直接调用。 |
| `megatron.py`、`megatron_inputs.py`、`megatron_observe.py`、`observe.py`、`flagscale.py` | 保留日志解析和样本摘要。按实际训练入口核实输入、参数、初态与观测点，取消通用命令渲染器和强制插桩。 |
| `cuda.py`、`cuda_observe.py`、`ascend.py` | 取消绑在执行流程中的硬件适配器，独立提供 CUDA 采样与昇腾导出解析，其他设备可使用原生工具。 |
| `replay.py`、`simulated.py` | 删除安装包里的合成实验后端。离线验证用[独立测试](../tests/training_rsi/README.md)和本地样例。 |

## 迁移与边界

旧版的命令、实验账本和复跑包依赖原版本。旧作业须先按原版本核实与收尾，不能把原目录当作新实验或绕过原设备锁。新会话恢复时由 Agent 对照本轮状态快照、原作业标识和各节点回执。脚本不再自动防止重复提交、证明训练语义、判定稳定收益或强制目录隔离。应核对实际部署权限和本轮证据，状态不明时避免重提。
