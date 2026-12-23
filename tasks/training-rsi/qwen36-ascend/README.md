# Qwen3.6 · 昇腾双机训练优化

任务编号 `qwen36-pilot`。在已配对的两台 Ascend 910C 机器上优化训练整步性能。使用 mock 数据，结论仅适用于本次输入和部署条件。

## 环境与训练条件

- 主节点已安装本分支 FlagScale-Agent 和训练环境。两台机器运行匹配的训练镜像与 Megatron，共享同一绝对路径的授权工作区。各使用 16 个逻辑 NPU，共 32 个。逐卡核对实际型号和可用容量，64 GiB 为待核实值。
- 使用环境中已有的双机启动器 `/root/flagscale-experiment/run_from_master.py`，由它协调对端。在主机上核实原生接口、两端训练入口、对端授权和校验程序。框架原生训练模板位于 `/root/flagscale-experiment/baseline/train.yaml`，仅用于确定模型和更新语义。不得沿用历史布局、检查点或工作目录。把需要的运行文件写到本轮工作区，保留原始模板不变。
- BF16，40 层，256 个专家，序列长度 16,384，全局 batch 32，`num_workers=0`。按模板使用种子 233 随机初始化。主 Agent 自主确定初始布局，核实实际加载的模型和更新参数。保证参考与候选初态相同，按逻辑参数对齐跨分片的摘要。
- 本次试验原定预算为最多启动 36 次，初始布局最多 3 种，候选最多 2 个，逐卡预留 2 GiB。采样关注 rank 0 和 16，采样时仍使用全部设备。以上仅是这份双机试验的约束。

## 测量与交付

1. 以可信训练入口建立参考。冒烟检查 3 步。正式运行预热 10 步，连续计时后 10 步。每步检查样本顺序、掩码、有效 token 和实际更新。禁止跳步，损失有限且满足 `|loss - reference| ≤ 0.001 + 0.001 × |reference|`。
2. 对照同一设备组，采用 3 对交替复测。各对节省量均须超过两组各自的步时极差和 1 ms。采样和正式计时分开。可从原生采样器读取 `kernel_details.csv`，按设备和训练步区分时间区间并集与热点累计值，缺少步号的事件单独标注。
3. 保存双机作业身份、日志、退出回执、配置和复跑命令。报告有效吞吐、数值误差、逐卡峰值、总卡时和适用范围。无法确认稳定收益时报告可复现基线或具体阻塞。未核实两端作业终态时禁止重提。

## 从主节点冷启动

从已安装当前分支的仓库根目录执行。准备好授权的模型服务配置，若使用 `FLAGSCALE_AGENT_CONFIG` 请指定绝对路径。先将 `TMPDIR` 设为两端可见的授权工作区。以下命令直接启动一次 FlagScale-Agent，由主 Agent 读取这份 Markdown 并做预检。授权和现场满足要求后会提交真实训练。只需预检时，把任务指令改成“只做只读预检并报告，不提交训练”。

```bash
task="$PWD/tasks/training-rsi/qwen36-ascend/README.md"
skill="$PWD/flagscale_agent/skills/training-rsi"
root=$(mktemp -d "${TMPDIR:?请指定授权共享工作区}/training-rsi.XXXXXXXX") || exit 1
root=$(cd "$root" && pwd -P) || exit 1
printf '本轮目录 %s\n' "$root"

run_training_rsi_agent() (
  set -eu
  umask 077
  test -r "$task" && test -r "$skill/SKILL.md" || exit 1
  test -d "$root"
  export FLAGSCALE_AGENT_CONFIG="${FLAGSCALE_AGENT_CONFIG:-${FLAGSCALE_HOME:-$HOME/.flagscale}/agent.yaml}"
  export FLAGSCALE_HOME="$root/.flagscale" FLAGSCALE_TASKS_DIR="$root/ledger"
  export FLAGSCALE_SKILL_ROLE=training-rsi/coordinator
  unset FLAGSCALE_SESSION_ROOT FLAGSCALE_SESSION_ID FLAGSCALE_TASK_ID FLAGSCALE_TASK_DEPTH
  unset FLAGSCALE_TASK_ROLE FLAGSCALE_PARENT_TRACE FLAGSCALE_CONTRACT_PATH
  unset FLAGSCALE_RESUME_PATH FLAGSCALE_OUTPUT_DIR FLAGSCALE_AGENT_BIN
  unset FLAGSCALE_TASK_READERS FLAGSCALE_AUDIT_REVIEWER
  mkdir -p "$root/tmp"
  export TMPDIR="$root/tmp"
  cd "$root"
  flagscale-agent "加载 training-rsi Skill（$skill），执行任务书 $task 。本轮目录 $root ，报告和复现材料写入 $root/delivery 。你已在本轮目录中，勿再次执行任务书的启动命令。先只读核实现场，已有本轮作业先查原单。主 Agent 和 Worker 只用本任务书、本轮证据及授权环境，禁止读写跨任务 memory、旧会话、其他任务和历史实验。按 Skill 的标准计划自主选择布局、基线与优化方案，按需派发原生 Worker，持续验证直至交付或报告具体阻塞。"
)

run_training_rsi_agent
```

保存打印的本轮目录。新目录隔离默认会话、任务记录、记忆和临时文件，原生文件与 Shell 工具仍能访问外部路径。模型配置仅供原生服务加载，不向远端传递凭据。对于本次独立实验，禁止访问或清理旧的本地与远端实验目录。

恢复时确认原主会话已经退出。沿用原来的 `root`、`task` 和 `skill`，只调用 `run_training_rsi_agent`。换终端时重新定义这些变量和函数，不重复创建目录。核对本轮记录、设备、进程及退出回执。状态不明时保留现场，不重提或强行释放资源。
