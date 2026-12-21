# TrainingRSI 任务 · Qwen3.6-35B-A3B 长序列训练

从授权节点中动态选择所需的空闲整机，优化纯文本训练，目标是缩短完成一次全局参数更新的稳态用时。用 [TrainingRSI](../../../flagscale_agent/skills/training-rsi/SKILL.md) 执行[机器可读任务书](task.yaml)。独立冷启动，不读取既往会话、实验日志、配置、脚本或报告。

## 初始环境和资源

下表记录当前四机任务的部署信息。执行时以本次 `task.yaml` 中的 `hardware`、`cluster`、`execution` 和 `framework` 为准。型号、节点、容器和路径都不能从目录名或示例推断。

| 项目 | 条件 |
|---|---|
| 调度端 | 用户的 Mac，已配置 FlagScale-Agent 模型服务、宿主机 SSH 及主机身份校验。通过 `execution.type: ssh_docker` 向已部署的容器提交和查询作业。 |
| 候选机器 | `10.8.1.105`、`10.8.1.106`、`10.8.1.155`、`10.8.2.151`、`10.8.1.137`、`10.8.1.23`、`10.8.1.40`、`10.8.1.170` |
| 设备 | 每台 8 张 NVIDIA H100 80GB。运行前重新探测，按四机整组分配，同组完成基线、候选和配对验证。不足四台暂停，不抢占设备。 |
| 基础镜像 | `flagscale/qwen-122b:20261202-h100-ssh`，镜像 ID 以 YAML 为准。`execution.python` 指定解释器。`framework.type: megatron` 使用 `framework.root` 下的 `framework.entry_module`。 |
| 隔离容器 | 八台候选机均已部署非特权容器 `liyuzhuo-trainingrsi-clean`。以当次预检为准，禁止复用挂载完整历史目录的旧容器。 |
| 共享存储 | 只读输入 `/public-nvme/flagscale/liyuzhuo/training-rsi-inputs`，本轮专用读写目录 `/public-nvme/flagscale/liyuzhuo/training-rsi-clean`。不得访问其他用户目录或干预已有作业。 |

本任务的 `blend.json` 仍需另备完整多源清单。当前隔离容器和空工作目录已安排给独立的 HLE 性能任务。要运行本任务，须先准备独立的容器和空工作目录，并更新本任务 YAML。不可把其他任务的清单改名替代。

### 当前容器的运行环境

- 这些容器使用宿主机网络、独立 IPC、128 GiB 共享内存、无限制的 memlock 和本机 RDMA 设备。除两个共享子目录外，还需 NVIDIA 设备标记 `/dev/null:/var/run/nvidia-container-devices/all:ro`。本次部署中 `10.8.1.23` 与 `10.8.1.137` 使用 `runc`，其余六台使用 `nvidia`。各机均启用 `--gpus all`，常驻进程仅为 `sleep infinity`，不运行 SSH 服务。
- `execution.python` 指向安装在新容器内的[线程兼容入口](container_python.py) `/opt/training-rsi/bin/python`，最终执行镜像内的 `/root/miniconda3/envs/flagscale-train/bin/python`。这组旧版 Docker 中普通 Python 可能无法创建线程。兼容入口仅对本进程及其子进程追加限制，让已被拒绝的 `clone3` 返回 `ENOSYS`，使 glibc 使用兼容的线程创建方式。重建容器后需在同一路径安装该文件并设置可执行权限，原镜像不包含此入口。
- 模型定义与分词器已放在只读输入根的 `model/`，对应清单字段 `"tokenizer": "model"`。随机初始化不需要权重。语料及混合清单须单独确认，不能用下面的格式示例代替。
- 容器启动和 GPU 可见性只能说明运行环境已就绪。完整预检还会核对入口、模型和数据。预检失败后再次运行时使用新的空探测目录。若 `init` 已写入账本，任务和部署未变时用 `resume`。如果更换过解释器或修改了任务书，使用新的实验根目录，保留原账本。

### 沿用本任务切换 CUDA 设备

1. 复制任务书到新目录，保留同目录的说明文件，给新实验指定独立 `task_id`。例如换用 H200 时，保持 `hardware.type: cuda`，把 `hardware.model` 改为 `NVIDIA H200`。型号需与设备报告的完整名称或型号前缀匹配。按实际规格核对 `hardware.bf16_peak_tflops_per_device`、`cluster.capacity_gib` 以及 `require_nvlink` 和 `require_rdma`。峰值由任务书提供，工具不会按型号查表。
2. 用有权使用的候选节点更新 `cluster.hosts`。所需整机数等于 `cluster.world_size` 除以 `cluster.devices_per_node`。若容器、挂载、解释器和训练入口不变，保留 `execution` 与 `framework`。换镜像时核实镜像 ID 和入口。这里没有指定或验证可用的 H200 节点。
3. 将下方启动命令中的 `task` 指向新 YAML，另建实验目录并重新预检。只有实际型号、容量、互联和环境满足要求且组内型号一致的整机才可入选。重新建立参考与基线，不沿用其他设备的运行单。

## 训练任务

| 条件 | 要求 |
|---|---|
| 模型 | Qwen3.6-35B-A3B，纯文本因果语言建模。40 层，隐藏维度 2048，Gated DeltaNet 与 Attention 按 3∶1 周期排列，MoE 共 256 个专家，每个 token 选 8 个。完整架构以模型目录中的定义为准。 |
| 模型与分词器 | 使用已授权的 Qwen3.6-35B-A3B 模型定义和对应的 HFTokenizerFS，词表大小 248320。 |
| 训练数据 | 使用已授权的 Qwen36 多源混合语料及完整的数据源和权重清单，按文档边界重置位置编号和注意力掩码，固定样本顺序和损失掩码。 |
| 初始状态 | 随机初始化，种子 233，初始化标准差 0.006，不加载检查点。各次对照使用相同的初始参数和数据起点。 |
| 每次更新 | 序列长度 32,768，全局 batch 为 256 条序列，合计 8,388,608 个 token 位置。按实际参与损失计算的有效 token 归一化，保持每次更新的样本和有效 token 一致。 |
| 精度 | BF16 训练，注意力 softmax、MoE 路由和梯度归约累积使用 FP32。 |
| 训练损失 | 保持语言模型损失及 MoE 全局负载均衡辅助损失（`global_aux_loss`），辅助损失系数为 0.001。 |
| 优化器 | Adam，学习率恒定为 1e-5，β₁ 为 0.9，β₂ 为 0.95，ε 为 1e-8，权重衰减 0.1，梯度裁剪阈值 1.0，损失缩放 1.0。 |

## 执行边界

从 Mac 发起预检，缺少授权资源、模型、分词器或完整混合清单时报告缺项。禁止缩小任务、切换到单源或模拟数据、借用其他人的目录或抢占设备。当前没有授权修改训练代码。独立实验不得复用历史输出。

## 首次使用

1. 核实八台候选机中允许使用的机器和外部预留。`cluster.hosts` 只列有使用权的节点，本次从表中的八台机器选择四台。当前适配器没有接入集群调度器，空闲检测和同一 Mac 用户的互斥锁无法代表外部授权。
2. 各候选机需要预先部署同名非特权容器，镜像摘要见任务书。容器内应能绑定本机 IP，使用 GPU、NVLink 和 RDMA，并能在选定的四机间建立训练连接。确认 `execution.python` 能执行镜像内的 `/root/miniconda3/envs/flagscale-train/bin/python`，并核对 `/workspace/qwen3.5-122b-a10b/FlagScale/flagscale/train/megatron/train_qwen35.py` 支持任务所需的 HFTokenizerFS 和纯文本训练。启动程序不会创建、重启或清理容器。
3. 仅绑定 `/public-nvme/flagscale/liyuzhuo` 下授权的两个共享子目录，宿主机和容器内使用相同绝对路径。`execution.inputs_dir` 只读，`execution.work_dir` 可写。每次独立实验使用新建的空工作目录和专属容器，跨机器看到同一份文件。禁止挂载父目录、历史输出、SSH 凭据或 Docker 套接字。每次运行有独立的 `<experiment_id>/<run_id>/` 目录。同一实验恢复时保留这些目录。
4. 输入根目录包含 `blend.json`、模型与分词器目录、已授权的完整语料。清单由数据提供者确认，程序核对声明和可读性，不能从文件名推断语料是否完整。下例只说明字段，路径和权重必须替换为真实清单的全部条目。

```json
{
  "complete": true,
  "tokenizer": "model",
  "sources": [
    {"prefix": "corpus/part_a", "weight": 0.4},
    {"prefix": "corpus/part_b", "weight": 0.6}
  ]
}
```

路径以输入根为基准，不接受链接或向上跳转。每个前缀应有非空的 `.bin` 和 `.idx` 文件。模型目录要有 `config.json`、`tokenizer.json` 和 `tokenizer_config.json`。预检核对清单、模型关键维度、分词器文件与训练入口摘要，以及数据文件大小和修改时间。缺少输入时，按预检报错补齐授权清单中的文件。

## 初筛和执行参数

初筛至少尝试两种不同工作划分。任务没有给定初始布局或性能结果。按实际预算设置 `budget.max_runs`、`budget.device_hours`、`budget.wall_minutes` 和单次耗时估计 `search.estimate_s`。本任务的 `search.timeout_s` 为 21,600 秒，达到查询上限不会终止远端训练。

`edits` 为对象。执行选项的键以 `execution_options` 为准，枚举和环境变量均为字符串，开关用布尔值 `true` 或 `false`。可选的 `patch` 为已授权的补丁名称，初筛不支持补丁。

| 执行选项 | 可用值或依赖 |
|---|---|
| `recompute` | `none`、`selective`、`full`。全量重算采用 `uniform`，每组 1 层 |
| `attention_backend` | `auto`、`flash`、`fused`、`unfused` |
| `moe_token_dispatcher_type` | `alltoall`、`allgather` |
| `sequence_parallel` | 仅当 TP > 1 时可用。TP 与 EP 均大于 1 时必须开启 |
| `tp_comm_overlap` | 依赖 `sequence_parallel` |
| `optimizer_cpu_offload` | 依赖 `use_precision_aware_optimizer` |
| `overlap_param_gather` | 同时依赖 `use_distributed_optimizer` 和 `overlap_grad_reduce` |
| `moe_shared_expert_overlap` | 要求 `moe_token_dispatcher_type` 为 `alltoall` |
| 其他布尔开关 | `use_precision_aware_optimizer`、`use_distributed_optimizer`、`overlap_grad_reduce`、`moe_grouped_gemm`、`moe_permute_fusion`、`cross_entropy_loss_fusion` |
| `NCCL_IB_HCA` | 逗号分隔的设备名，可指定数字端口，列表开头可加 `=` 精确匹配 |
| `NCCL_PROTO` | `LL`、`LL128`、`Simple` |
| `NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS`、`NCCL_IB_QPS_PER_CONNECTION` | `"1"` 至 `"99"` |
| `OMP_NUM_THREADS` | `"1"` 至 `"999"` |
| `CUDA_DEVICE_MAX_CONNECTIONS` | `"1"` 至 `"32"` |

## 预检和启动

以下命令从 FlagScale-Agent 仓库根目录开始，在已安装本项目的 Python 环境执行。Mac 需要能按 IP 免交互登录宿主机，并保留主机身份校验。独立设置 `TRAINING_RSI_STORAGE_ROOT`，任务 YAML 不能扩大该授权。恢复或独立复跑时也要在同一终端保留此变量。新开终端需恢复本次 `root` 和授权变量，并重新设置 `task`、`skill` 和下方函数。需在当前 Python 环境安装该分支的 FlagScale-Agent，确保可从实验目录调用 `flagscale-agent`。

```bash
task="$PWD/tasks/training-rsi/qwen36-h100/task.yaml"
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
  flagscale-agent "加载 training-rsi Skill，执行 ${task} 指定的训练优化实验。Skill 在 ${skill}。仅使用本轮目录 ${root}，实验账本 ${root}/search，交付目录 ${root}/delivery。已有账本先查状态并按需恢复，没有账本才 init。自主选择布局、基线和下一步，使用原生 Worker，完成验证并导出结果或报告具体阻塞。"
)

python "$skill/scripts/run.py" preflight "$task" --root "$root/probe" &&
  run_training_rsi_agent
```

预检只读远端并在 Mac 保存探测结果，不会启动训练。输出的 `platform` 为任务指定的型号，`observed_model` 为入选组实测的完整型号，`nodes` 为本次可用节点。正式运行由原生 FlagScale-Agent 主会话接管，`init` 会重新探测和绑定设备。主会话与子任务从同一 `FLAGSCALE_AGENT_CONFIG` 加载模型服务，先核对其中的 provider、model、base_url 和凭据来源。保存 `root` 输出的绝对路径。

每次实验有独立的 `FLAGSCALE_HOME`、任务账本、会话目录和临时目录，模型服务配置沿用本机设置。模型服务会收到任务快照和所选证据。远程训练仅接收任务参数和运行代码。原生会话具备通用文件和 shell 工具，独立目录只隔离默认记忆和任务记录。务必限制到本次授权环境。

## 设备绑定和恢复

两次采样核对空闲、宿主机与容器设备 UUID、镜像和挂载，按 NVLink、RDMA 端口、路由与共享目录选择整组。预检无法证明端到端带宽。记录见 `facts/device-probes/`、`device-group.json` 和初始化后的 `facts/cluster.json`。每次下单前重查原组并取得全部 GPU 锁，生成 hostfile。Mac 分别向四台容器发起同一作业的四个 torchrun 节点，使用统一的 rendezvous 地址和运行凭据，无需容器之间再做 SSH。训练只在远端执行。

```bash
python "$skill/scripts/run.py" status "$root/search"
```

确认旧主会话已退出后，用原来的 `root`、`task` 和 `skill` 再调用 `run_training_rsi_agent`，不要再次执行创建临时目录的命令。只需续办中断请求时，可单独执行 `python "$skill/scripts/run.py" resume "$root/search"`。它只完成已有请求，后续决策由原生主会话继续。版本 1 的账本与复跑包须由原版本恢复。切换版本前先确认旧任务已结束且锁已释放。版本 2 按设备 UUID 共用 `devices.sqlite`，只读检查原有锁库。不要用两版同时申请资源。

预检只探测一次。正式运行首次选机不足四台时会退避重查，本任务的 `search.allocation_wait_s` 设为 60 秒。若仍不足，查看探测记录，资源恢复后用同一目录继续。已选组不可静默换机。必须换机时，在确认旧单已终止后启动新实验，重建数值参考和性能基线。对照时不跨组计算收益。

提交前写入 `orders/`、`runs/<run_id>/submitted.json`。断线或进程消失时先查看 `last-status.json`，沿用本轮 `resume`。对已提交的单次训练只查询原单，核对容器、节点、启动标识与退出回执。四台均能确认终态后才释放锁。已提交但缺少退出回执、节点未接单或容器已丢失时，需由维护者核实原单状态。不要删除锁、清理进程或换编号重提。预检或提交异常返回码为 2，验收阻塞为 1。

## 验收与交付

| 测量用途 | 示例中的更新窗口 |
|---|---|
| 可运行性检查 | 3 步，无性能计时 |
| 短参考、初筛、基线平局复测和试跑 | `measurement.screen` 预热 3 步，计时第 4–8 步 |
| 性能采样 | 使用同一短窗口，回执需包含指定的 `captured_ranks` 和 `trace`，不参与性能比较 |
| 正式参考、配对复测和独立复跑 | `measurement` 固定预热 70 步，连续计时第 71–100 步。正式验收需要完整的 100 步参考 |

运行回执 `receipt.json` 中的 `workload_id`、`devices`（按 rank 排列的 GPU UUID）、`environment`、`entry_id`、`tokenizer_id` 和 `initial_id` 须与参考一致。当前版本无法证明不同分片初态摘要对应相同的逻辑参数，即使种子相同也会拒绝比较。逐卡 `peak_gib` 不能超过任务声明和设备实测容量中的较小值。

`updates` 逐步核对 `sample_id`、`mask_id` 和有效 `tokens`。每步 `samples` 为 256，`skipped` 为 `false`。示例的损失容差为 `|loss - ref| ≤ 0.001 + 0.001 × |ref|`，预热步也参与核验。

平均步时为 `window.elapsed_ms / window.count`。MFU 百分比为同一窗口的 `tflops_per_gpu` 均值除以 `hardware.bf16_peak_tflops_per_device` 再乘 100（当前为 989.4）。仅同组、同入口、等工作量、相同窗口且未采样的结果可比较。正式收益至少需要两对交替复测，最小配对节省时间须超过两组各自的极差和 `measurement.min_delta_ms`。交付版本还需在独立运行目录通过复跑。

主 Agent 已导出时直接查看结果。手工导出需要新目录。

```bash
if [ ! -d "$root/delivery" ]; then
  python "$skill/scripts/run.py" export "$root/search" --out "$root/delivery"
fi
cat "$root/delivery/comparison/summary.md"
```

需要再次从交付包独立启动真实训练时，确认原设备组可用并保留卡时。仅在交付包包含 `reproduce/` 时运行以下命令。独立复跑本身不产生提速结论。通用参数和结果文件见[工具说明](../../../flagscale_agent/skills/training-rsi/references/tools.md)。

```bash
python "$skill/scripts/run.py" reproduce "$root/delivery/reproduce" --root "$root/recheck"
```
