# TrainingRSI 任务 · Qwen3.6 昇腾双机试验

使用 [TrainingRSI](../../../flagscale_agent/skills/training-rsi/SKILL.md) 执行[任务定义](task.yaml)。在已经配对的两台昇腾 910C 机器上验证训练优化流程。每台使用 16 个逻辑 NPU。任务使用 mock 数据，结论限于该输入与集群条件。

任务书使用 `schema_version: 2`。`hardware.type` 选 `ascend`，`hardware.model` 记录本次设备型号。`cluster.world_size` 为 32，`cluster.devices_per_node` 为 16。`execution.type` 选 `paired_launcher`，由主节点启动器协调对端。`framework.type` 选 `flagscale`，按 YAML 模板构造训练输入。启动前由操作者核实两机实际型号与容量，双机启动器会核对两端训练入口和验证脚本。

## 训练条件和验收

- 训练模板提供完整模型与更新规则。本次训练使用 BF16、40 层、256 个专家、长度 16,384、全局批量 32，种子 233 随机初始化。以同一模板生成可比较的参考，初始并行布局由主 Agent 提出。
- 使用真实训练入口，先验证部署和每个逻辑设备的可用容量。YAML 中的 64 GiB 为待核实容量。修改约束时建立新实验，保留原任务快照。
- 可运行性检查 3 步，测量时预热 10 步，连续计时后 10 步。对照逐步 loss，绝对容差和相对容差均为 0.001。正式复测采用 3 对交替对照。每对节省量都要超过两组各自的极差和 1 ms。
- 总计最多启动 36 次。采样默认查看 rank 0、16，仍占用全部设备。交付配置、有效吞吐、误差、逐卡显存和总卡时。未确认稳定收益时报告基线或阻塞项。

## 部署与启动

两端须能读写相同绝对路径，安装匹配的训练镜像与 Megatron。FlagScale-Agent 主会话在主节点运行，`execution.launcher` 指向 `/root/flagscale-experiment/run_from_master.py`。启动器旁需有 `baseline/train.yaml` 及其依赖。训练模板不得指向历史检查点或其他实验的工作目录。加载前核实模板、入口和对端均属于当前授权环境。

从主节点已安装 FlagScale-Agent 的仓库根目录运行。以下命令会提交真实训练。确认当前分支已安装，`FLAGSCALE_AGENT_CONFIG` 指向本次授权使用的模型服务配置。`TMPDIR` 需指向两台机器均可使用的授权工作位置。

```bash
task="$PWD/tasks/training-rsi/qwen36-ascend/task.yaml"
skill="$PWD/flagscale_agent/skills/training-rsi"
root=$(mktemp -d "${TMPDIR:-/tmp}/training-rsi.XXXXXXXX") || exit 1
root=$(cd "$root" && pwd -P)
printf '实验目录 %s\n' "$root"

run_training_rsi_agent() (
  set -eu
  export FLAGSCALE_AGENT_CONFIG="${FLAGSCALE_AGENT_CONFIG:-${FLAGSCALE_HOME:-$HOME/.flagscale}/agent.yaml}"
  export FLAGSCALE_HOME="$root/.flagscale" FLAGSCALE_TASKS_DIR="$root/ledger"
  export FLAGSCALE_SKILL_ROLE=training-rsi/coordinator
  unset FLAGSCALE_SESSION_ROOT FLAGSCALE_SESSION_ID FLAGSCALE_TASK_ID FLAGSCALE_TASK_DEPTH
  unset FLAGSCALE_TASK_ROLE FLAGSCALE_PARENT_TRACE FLAGSCALE_CONTRACT_PATH
  unset FLAGSCALE_RESUME_PATH FLAGSCALE_OUTPUT_DIR FLAGSCALE_AGENT_BIN
  mkdir -p "$root/tmp"
  export TMPDIR="$root/tmp"
  cd "$root"
  flagscale-agent "加载 training-rsi Skill，执行 ${task} 指定的训练优化实验。Skill 在 ${skill}。仅使用本轮目录 ${root}，实验账本 ${root}/search，交付目录 ${root}/delivery。已有账本先查状态并按需恢复，没有账本才 init。自主选择布局、基线和下一步，使用原生 Worker，完成验证并导出结果或报告具体阻塞。"
)

run_training_rsi_agent
```

恢复时确认旧主会话已退出，使用保存的 `root` 重新调用 `run_training_rsi_agent`。不要创建新目录。`resume` 工具只续办原请求，下一步由主 Agent 决定。

## 训练入口与观测

- `model.spec`、`data.spec`、`update.spec` 和 `cluster.inventory` 可引用相对任务文件的 YAML。`framework.template` 显式指向训练模板，本任务使用启动器旁的 `baseline/train.yaml`。模型和优化器约束合入 `train.model`，数据参数合入 `train.data`。模板、补丁和入口均为受信任的本地训练代码，只对可信任务执行。
- 对使用单进程 map-style DataLoader 的任务，观察器按 DP 和微批还原全局样本索引。其他数据管线由训练校验器逐步提供 `sample_id`。非等长 mock 数据还需在 `validation.json` 的每条更新提供有效 `tokens`。不同分片的初始化参数无法直接比对时，校验器需提供统一的 `initial_id`。续训需提供 `checkpoint`、`digest` 和以样本计的 `data_cursor`，并由校验器返回 `checkpoint_digest`。
- `search.profile_ranks` 只限定采集范围，采集时仍占用全部设备。Skill 读取各 `traces/rank-<rank>/` 下的 `capture.json` 和单份 `kernel_details.csv`，按设备和训练步分别汇总热点与时间区间并集。缺少步号的行标记为 `unassigned`。可选的 `profile/evidence.json` 只提供额外事件和显存分配观测，不能覆盖实测摘要。
- `search.selective_extra_gib` 是选择性重算的逐卡额外激活上界，接受所有卡共用的标量或与设备数等长的数组。`search.switch_extra_gib` 按 `overlap_grad_reduce`、`overlap_param_gather` 和 `tp_comm_overlap` 分别提供逐卡上界数组。单位均为 GiB。
- 启动器使用 `search.timeout_s` 作为单次训练超时，默认 1800 秒。卡时按训练工作目录出现后到收集结束的区间估计。

恢复时按运行 ID 查询已提交的作业。若未收到终态回执，检查对应的 `handle.json` 和 `supervisor.log`，待回执落盘再恢复。若监督进程也已丢失，需要先核实两端作业终态。程序不会自动重提状态不明的作业。

状态查询、恢复与导出命令见[通用工具说明](../../../flagscale_agent/skills/training-rsi/references/tools.md)。
