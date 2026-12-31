> 部署示例。机器地址与目录为占位符。原样使用时不要连接设备或提交作业。请先复制任务书，按本轮授权替换机器、容器、路径和访问方式。

# Qwen3.6-35B-A3B · 多源长序列训练优化

任务编号 `qwen36-text-h100`。在授权四机上优化纯文本因果语言建模任务的整步耗时，核对稳定收益和可复现性。保持完整的 Qwen36 多源混合语料、训练语义与工作量不变。当前没有修改训练代码的授权。

## 输入与部署前提

**本任务须另备完整清单、独立容器和空工作目录。** 下表给出部署规格，所列容器及工作目录已分配给独立的 HLE 任务，不能直接使用或接管。运行训练前由资源提供方更新本文的授权容器与路径。缺少任一前提时仅做只读核对，报告缺项。

输入根下的 `blend.json` 须由数据提供者确认完整，包含 `complete: true`、`tokenizer: model` 及 `sources`。每个源须提供相对前缀 `prefix` 和正权重 `weight`，至少两个不同源，必须覆盖清单全部来源。检查非空的 `.bin` 和 `.idx`，以及 `model/` 下的 `config.json`、`tokenizer.json` 和 `tokenizer_config.json`。禁止使用其他任务的清单、子集、单源或模拟数据。

## 初始环境与授权

| 项目 | 条件 |
|---|---|
| 发起端 | Mac 上的 FlagScale-Agent，通过 SSH 在候选宿主机执行 Docker 命令。训练仅在远端容器内进行。 |
| 候选 IP | `192.0.2.10`、`192.0.2.11`、`192.0.2.12`、`192.0.2.13`、`192.0.2.14`、`192.0.2.15`、`192.0.2.16`、`192.0.2.17` |
| 资源 | 从八台候选机动态选择四台，每台 8 张 NVIDIA H100 80GB，共 32 卡。核实外部预留、GPU UUID、NVLink、RDMA、路由与共享目录。 |
| 镜像 | `<training-image>`，ID 为 `sha256:<image-id>` |
| 容器 | 非特权 `example-trainingrsi`，宿主网络、独立 IPC、128 GiB 共享内存、无限制 memlock、可见本机 GPU 和 RDMA 设备。 |
| 只读输入 | `/mnt/example/training-rsi-inputs` |
| 读写工作区 | `/mnt/example/training-rsi-clean` |
| 解释器 | 容器内 `/opt/training-rsi/bin/python`，预部署的线程兼容入口，最终执行 `/root/miniconda3/envs/flagscale-train/bin/python`。原始镜像不含兼容入口，使用前验证线程创建。 |
| 训练框架 | `/workspace/qwen3.5-122b-a10b/FlagScale` 下的 FlagScale / Megatron。模块 `flagscale.train.megatron.train_qwen35`。 |

只允许上述两个共享子目录同路径挂载，对照挂载表检查读写权限。允许 NVIDIA 设备标记 `/dev/null:/var/run/nvidia-container-devices/all:ro`。禁止挂父目录、旧实验、SSH 凭据或 Docker 套接字。不得访问其他人的目录、枚举父目录、跟随越界链接、重建容器或干预已有作业。容器名与镜像标签不能代替实际核验。

## 固定训练语义

随机初始化 `seed=233`，不加载检查点。每次更新 256 条长度 32,768 的序列，共 8,388,608 个 token 位置。逐步核对真实有效 token。下表按框架参数名标明需要保持的条件，**不指定初始并行布局、微批、实现路线或候选列表**。

| 范围 | 要求 |
|---|---|
| 模型和精度 | `enable_vision=false`、`add_bias_linear=false`、`attention_softmax_in_fp32=true`、`precision=bf16` |
| 长度 | `seq_length=32768`、`max_padding_length=32768`、`max_position_embeddings=262144` |
| 层及维度 | `num_layers=40`、`hidden_size=2048`、`num_attention_heads=16`、`kv_channels=256` |
| 分组与归一化 | `num_query_groups=2`、`group_query_attention=true`、`qk_layernorm=true`、`normalization=RMSNorm`、`norm_epsilon=0.000001` |
| 前馈与嵌入 | `swiglu=true`、`untie_embeddings_and_output_weights=true` |
| 位置编码 | `position_embedding_type=mrope`、`rotary_percent=0.25`、`rotary_base=1000000`、`mrope_section=[11,11,10]` |
| 线性注意力 | `experimental_attention_variant=gated_delta_net`、`linear_attention_freq=4`、`linear_conv_kernel_dim=4` |
| 线性注意力头 | `linear_key_head_dim=128`、`linear_value_head_dim=128`、`linear_num_key_heads=16`、`linear_num_value_heads=32` |
| 门控与归一化 | `layernorm_zero_centered_gamma=true`、`attention_output_gate=true` |
| 专家 | `num_experts=256`、`moe_router_topk=8`、`moe_ffn_hidden_size=512`、`moe_shared_expert_gate=true`、`moe_shared_expert_intermediate_size=512` |
| 路由与辅助损失 | `moe_router_dtype=fp32`、`moe_router_load_balancing_type=global_aux_loss`、`moe_aux_loss_coeff=0.001` |
| 词表与初始化 | `vocab_size=248320`、`make_vocab_size_divisible_by=64`、`init_method_std=0.006` |
| 损失和梯度 | `calculate_per_token_loss=true`、`accumulate_allreduce_grads_in_fp32=true`、`gradient_accumulation_fusion=false` |
| 批量与优化器 | `global_batch_size=256`、`optimizer=adam` |
| 学习率 | `lr=0.00001`、`min_lr=0.00001`、`lr_decay_style=constant` |
| 衰减与 Adam | `weight_decay=0.1`、`adam_beta1=0.9`、`adam_beta2=0.95`、`adam_eps=1e-8` |
| 裁剪与缩放 | `clip_grad=1`、`loss_scale=1` |
| 数据 | `tokenizer_type=HFTokenizerFS`、`reset_position_ids=true`、`reset_attention_mask=true`、`create_attention_mask_in_dataloader=false` |

## 现场操作

1. 先做只读预检。两次采样核实整机空闲和宿主机、容器内的 UUID 一致性，核对镜像、互联和挂载。核对各机入口 `flagscale/train/megatron/train_qwen35.py` 的摘要、模型维度、分词器、清单和数据文件。前缀从授权输入根解析，拒绝链接或向上跳转。没有授权或输入不符时报告阻塞。
2. 根据现场证据自行选择兼容的整组。首次资源不足可在 60 秒内重查，仍不足四台时暂停，不抢占。每次提交前复核原组，取得全部设备互斥锁，记录 rank 与 UUID 映射。全程沿用同组，必须换组时先核实旧作业结束，再另起实验重建参考和基线。仅凭空闲采样或本地锁不能证明外部使用权。
3. 每轮和每次运行使用独立目录。由 Mac 分别经 SSH 和 `docker exec` 在四个容器启动同一分布式作业，按实际部署使用 `python -m torch.distributed.run`。统一 rendezvous 地址、端口、作业标识和总节点数，各节点使用独立 node rank 和日志，无需容器间 SSH。单次查询等待上限 21,600 秒，超时后核对原作业，四机均确认终态后才能释放锁。
4. 依据现场版本组织参数并核实最终生效值。`--data-path` 按清单顺序传入权重及绝对前缀，缓存写入本轮工作区。确认 `--padded-vocab-size 248320`，避免随切分改变词表。注意布尔选项的反向拼写，包括 `--no-enable-vision`、`--disable-bias-linear`、`--no-gradient-accumulation-fusion` 和 `--no-create-attention-mask-in-dataloader`。核实纯文本 mRoPE 在各阶段收到正确的 `position_ids`，按实际并行实现检查 `CUDA_DEVICE_MAX_CONNECTIONS` 等依赖。
5. 开启逐步日志与吞吐统计（`--log-interval 1 --log-throughput`），关闭评估，确保评估间隔为正且超过本次总步数。记录初始参数的可比证据、每步样本顺序、掩码、有效 token、损失、更新进度和逐卡峰值。跨分片时只核对相同随机种子不足以证明初态等价。

## 测量与交付

- 用可信原始入口建立本轮数值参考。冒烟检查 3 步。短参考、初筛和短试跑预热 3 步、计时 5 步。采样单独运行，排除在速度对照之外。
- 结合显存余量、通信开销和流水线空泡选择起点。一个实测合格的布局即可作为基线 A。后续优化若改变了布局取舍，可改选基线，记录新版本和理由，保留原版证据。初筛时若要比较不同布局，先核实初态、工作量和数值可比，再用同一设备组、相同短窗口的有效吞吐作比较。
- 正式参考、正式对照每次运行和独立复跑均为 100 步。前 70 步预热，计时第 71 至 100 步。包括预热在内逐步检查数据、初态、掩码与更新一致性。禁止跳步，损失必须有限，满足 `|loss - reference| ≤ 0.001 + 0.001 × |reference|`。不可比的结果不得作为提速证据。
- 同组、同入口、同工作量与计时边界下，对基线 A 和候选 B 做 AB、BA 两对交替复测。两对复测中分别固定 A、B 的版本，不混用不同版本的结果。最小配对步时节省量必须超过两组各自的极差。最终版本另建目录独立复跑。
- 报告平均步时、窗口内有效 token 总量除以实际秒数所得的集群 tokens/s、窗口平均单卡训练 TFLOP/s 除以单卡 BF16 峰值 989.4 TFLOP/s 得到的 MFU 百分比、显存峰值、数值误差、卡时和复现命令。无稳定提升时交付合格基线或阻塞证据，不用短筛结果替代正式验证。

## 从 Mac 冷启动

从已安装当前分支的仓库根目录执行。准备好授权的模型服务配置，若使用 `FLAGSCALE_AGENT_CONFIG` 请指定绝对路径。确认宿主机已有免交互 SSH 和主机身份校验。以下命令直接启动一次 FlagScale-Agent，由主 Agent 读取这份 Markdown 并做预检。授权和现场满足要求后会提交真实训练。只需预检时，把任务指令改成“只做只读预检并报告，不提交训练”。

```bash
task="$PWD/tasks/training-rsi/qwen36-h100/README.md"
skill="$PWD/flagscale_agent/skills/training-rsi"
root=$(mktemp -d "$HOME/training-rsi.XXXXXXXX") || exit 1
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
