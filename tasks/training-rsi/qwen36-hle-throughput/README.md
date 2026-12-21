# Qwen3.6-35B-A3B · HLE 纯文本训练吞吐实验

本任务的编号为 `qwen36-hle-throughput`。在四台 H100 机器上，用三份 HLE 对话转换出的纯文本，测量固定训练工作量下的稳态吞吐和模型 FLOPs 利用率（MFU）。结论只适用于本任务。不得据此推断逐消息监督微调的训练效果、模型质量或其他语料上的收益。

## 数据边界

使用以下三个 JSONL 文件的全部对话。每条对话对应一个文档，保留文件内顺序和消息顺序，包含所有角色。每条消息写成 `role + "\n" + content`，相邻消息用 `"\n\n"` 分隔。以 `model` 目录中的分词器编码整条对话，末尾追加一个 EOS。丢弃原始消息的 `loss` 字段，不保留逐消息损失掩码。训练采用纯文本因果语言建模，仍须校验训练产生的损失和实际生效的掩码。

| 原始文件 | 只读输入目录中的索引前缀 | 对话数 | token 数 | 混合比例 |
|---|---|---:|---:|---:|
| `hle_0816_round1.jsonl` | `hle/hle_0816_round1` | 953 | 41,350,178 | 14.5603% |
| `hle_0816_round2.jsonl` | `hle/hle_0816_round2` | 115 | 6,179,864 | 2.1761% |
| `hle_tool.jsonl` | `hle/hle_tool` | 5,420 | 236,462,287 | 83.2636% |
| 合计 | | 6,488 | 283,992,329 | 100% |

以上是本次索引回读的实际计数。最长文档有 63,429 个 token，转换时不截断，训练读取时按 32,768 个 token 组织序列。每个文档末尾有一个 EOS。第三份语料中还出现了两个与分词器 pad ID 相同的 token，吞吐统计按训练时实际的 `loss_mask` 计算。索引与数据文件的 SHA-256 摘要保存在输入根下的 `hle/stats.json`。

正式窗口含预热共 100 步，处理 838,860,800 个 token 位置，约为语料总量的 2.95 倍。训练加载器会跨轮次重复使用样本，对照双方保持样本顺序一致。报告单独标注重复采样和纯文本口径，不能将结果当作原混合数据实验的复现。

训练只读取 `hle-blend.json` 指定的索引语料。清单须有 `complete: true`、`tokenizer: model` 和上表三个源，每个源的权重按该源实际编码后的 token 数占三源总数的比例计算，包含追加的 EOS。每个前缀都要有非空的 `.bin` 和 `.idx`，模型目录应有 `config.json`、`tokenizer.json`、`tokenizer_config.json`。缺少输入、清单不符或权重无法核实时停止并报告，禁止补入其他语料、模拟数据或历史配置。

## 资源与训练约束

- 从 Mac 通过 SSH 在候选宿主机的 `liyuzhuo-trainingrsi-clean` 容器内执行。按同目录的 [task.yaml](task.yaml) 的 `cluster.hosts` 动态从八台候选机选择四台获准使用、空闲且兼容的机器。每台 8 张 H100 80 GiB，共 32 张。核实设备 UUID、容器和镜像、NVLink、RDMA、路由及共享挂载。绑定后复测沿用同组设备，不抢占、不换组。
- 容器内使用 `/opt/training-rsi/bin/python` 和 YAML 指定的 FlagScale/Megatron 入口。只允许输入目录 `/public-nvme/flagscale/liyuzhuo/training-rsi-inputs` 只读挂载，工作目录 `/public-nvme/flagscale/liyuzhuo/training-rsi-clean` 可写。不得访问其他用户目录。
- 当前容器的空工作目录首次使用权只给本任务。恢复时保留本轮目录和标识。其他任务，包括以后正式运行的四十余源混合语料任务，必须另备容器和新的空工作目录。不得清空、接管或复用已有实验目录。
- 使用 BF16、32,768 序列长度、全局 batch 256。按文档边界重置位置和注意力掩码。使用种子 233 随机初始化，不加载检查点。模型、优化器和更新语义按本任务 YAML 冻结。主 Agent 自主选择初始布局、基线、优化方向和下一轮实验，保持训练语义不变。

## 测量与验收

1. 在本轮建立数值参考。冒烟检查 3 步，初筛至少尝试两种不同布局，短窗口预热 3 步、计时 5 步。正式参考及正式测量各运行 100 步，前 70 步预热，只统计第 71 至 100 步。性能采样另行执行，带 profiler 的运行不计入速度对照。
2. 对照双方使用同一初始状态、训练入口、分词器和输入。逐步核对样本顺序、有效 token 数、训练掩码和更新进度。不得跳步，损失须有限且满足 `|loss - reference| ≤ 0.001 + 0.001 × |reference|`。数值或样本校验失败的运行不得用于性能结论。
3. 用计时窗口的有效 token 总数除以实际耗时秒数得到集群吞吐。MFU 取该窗口的平均单卡训练 TFLOP/s 除以单卡 BF16 峰值 989.4 TFLOP/s，按百分比报告。输出平均步时、有效 tokens/s、MFU、显存峰值和数值误差。
4. 采用 AB、BA 两对交替复测，对照本轮冻结基线。按 Skill 验收稳定收益并独立复跑后再交付。没有稳定收益时报告已验证的基线或具体阻塞，不将短窗口结果当成正式收益。

## 从 Mac 独立启动

在安装了当前分支 FlagScale-Agent 的 Python 环境中，从仓库根目录执行。Mac 应已配置模型服务、非交互 SSH 和主机身份校验。先确认外部资源授权。保存打印出的新实验目录，禁止复用其他账本。以下命令先做独立预检，成功后才启动主 Agent。只做预检时，去掉最后的 `&&` 和调用函数的最后一行。

```bash
task="$PWD/tasks/training-rsi/qwen36-hle-throughput/task.yaml"
skill="$PWD/flagscale_agent/skills/training-rsi"
export TRAINING_RSI_STORAGE_ROOT=/public-nvme/flagscale/liyuzhuo
root=$(mktemp -d "$HOME/training-rsi.XXXXXXXX") || exit 1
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
  flagscale-agent "加载 training-rsi Skill，执行 ${task} 指定的 HLE 纯文本吞吐和 MFU 实验。Skill 在 ${skill}。本轮目录 ${root}，实验账本 ${root}/search，交付目录 ${root}/delivery。主 Agent 和所有 Worker 只使用本任务书、本轮快照和本轮授权资料，禁止读取其他任务书、旧会话和以往实验，禁止跨任务读写 memory。没有账本才 init，已有本轮账本先查状态并按需恢复。自主选择布局、基线和下一步，使用原生 Worker，保持样本和数值校验，完成验证并导出结果或报告具体阻塞。"
)

python "$skill/scripts/run.py" preflight "$task" --root "$root/probe" &&
  run_training_rsi_agent
```

预检不提交训练。核对此次预检的 `nodes`、`device_count`、`observed_model`、`sources` 和 `input_id`。正式初始化在 `$root/search` 重新选机并绑定，预检目录不能当作实验账本。主 Agent 和所有 Worker 只使用本轮快照与本任务资料，禁止跨任务读写 memory、读取其他任务书、会话和以往实验。独立目录用于隔离默认会话、记忆和任务记录，原生工具仍具备通用文件和 shell 能力。

## 查看与恢复

```bash
python "$skill/scripts/run.py" status "$root/search"
```

确认本轮旧主会话已退出后，保留相同 `root`、`task`、`skill` 和存储授权，仅调用 `run_training_rsi_agent`。如只需完成初始化或续办未决请求，可使用 `python "$skill/scripts/run.py" resume "$root/search"`。已提交作业状态不明时，按原单核实，禁止另起作业、删除锁或重建容器。
