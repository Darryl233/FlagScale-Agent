$training-rsi

> 部署示例。机器地址与目录为占位符。原样使用时不要连接设备或提交作业。请先复制任务书，按本轮授权替换机器、容器、路径和访问方式。

# Qwen3.6-35B-A3B · HLE 纯文本训练吞吐实验

请在当前 FlagScale-Agent 会话中使用内置 `training-rsi` Skill，担任主 Agent，实际执行以下实验。按 Skill 的标准计划先做只读预检，确认授权、资源和输入符合要求后，通过 SSH 提交真实训练。自主选择初始布局、建立基线，按问题委托研究与实验 Worker，按需进行全局联合设计，持续优化并独立复验，直到交付或遇到具体阻塞。不要另启主 Agent。

## 本轮工作范围

- Mac 上沿用本轮指定的独立目录。若启动时已经为当前目录单独设置了 `FLAGSCALE_HOME` 和 `FLAGSCALE_TASKS_DIR`，就用当前目录。否则在当前用户主目录下新建唯一的空目录。报告本轮绝对路径。共享搜索记录放在本轮的 `search/`，报告、最终配置、补丁和复现材料放在 `delivery/`。不得把代码仓库当作实验工作区。
- 主 Agent 和所有 Worker 只使用本任务书、内置 Skill、本轮证据及下文授权的环境。禁止读写跨任务记忆、旧会话以及其他实验的记录、报告或提案。把这些边界传给每位 Worker。若当前上下文已经混入历史实验结果，停止并报告，不得声称独立冷启动。

## 优化目标

在相同工作量下提高集群有效 tokens/s 和 MFU，用实测结果说明吞吐、MFU 和步时相对本轮基线的变化，注明所用基线版本。

本任务的编号为 `qwen36-hle-throughput`。在四台 H100 机器上，用三份 HLE 对话转换出的纯文本，测量固定训练工作量下的短程吞吐和模型 FLOPs 利用率（MFU）。结论只适用于本任务。不得据此推断长时间稳态性能、逐消息监督微调的训练效果、模型质量或其他语料上的收益。

## 数据边界

使用以下三个 JSONL 文件的全部对话。每条对话对应一个文档，保留文件内顺序和消息顺序，包含所有角色。每条消息写成 `role + "\n" + content`，相邻消息用 `"\n\n"` 分隔。以 `model` 目录中的分词器编码整条对话，末尾追加一个 EOS。丢弃原始消息的 `loss` 字段，不保留逐消息损失掩码。训练采用纯文本因果语言建模，仍须校验训练产生的损失和实际生效的掩码。

| 原始文件 | 只读输入目录中的索引前缀 | 对话数 | token 数 | 混合比例 |
|---|---|---:|---:|---:|
| `hle_0816_round1.jsonl` | `hle/hle_0816_round1` | 953 | 41,350,178 | 14.5603% |
| `hle_0816_round2.jsonl` | `hle/hle_0816_round2` | 115 | 6,179,864 | 2.1761% |
| `hle_tool.jsonl` | `hle/hle_tool` | 5,420 | 236,462,287 | 83.2636% |
| 合计 | | 6,488 | 283,992,329 | 100% |

以上是本次索引回读的实际计数。最长文档有 63,429 个 token，转换时不截断，训练读取时按 32,768 个 token 组织序列。每个文档末尾有一个 EOS。第三份语料中还出现了两个与分词器 pad ID 相同的 token，吞吐统计按训练时实际的 `loss_mask` 计算。索引与数据文件的 SHA-256 摘要保存在输入根下的 `hle/stats.json`。

每次正式运行含预热共 10 步，处理 83,886,080 个 token 位置，其中计时的 5 步占 41,943,040 个位置。对照双方保持样本顺序一致，吞吐按计时段实际有效 token 数计算。报告标注纯文本口径和计时区间，不能将结果当作原混合数据实验的复现。

训练只读取 `hle-blend.json` 指定的索引语料。清单须有 `complete: true`、`tokenizer: model` 和上表三个源，每个源的权重按该源实际编码后的 token 数占三源总数的比例计算，包含追加的 EOS。每个前缀都要有非空的 `.bin` 和 `.idx`，模型目录应有 `config.json`、`tokenizer.json`、`tokenizer_config.json`。缺少输入、清单不符或权重无法核实时停止并报告，禁止补入其他语料、模拟数据或历史配置。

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

本轮授权使用上表已有的专属容器和工作区。全新实验须确认远端工作区为空且专属。若有记录，仅在确认属于本轮且原作业状态明确时恢复。否则停止并报告，禁止清空、复用或接管历史目录。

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

1. 先做只读预检。两次采样核实整机空闲和宿主机、容器内的 UUID 一致性，核对镜像、互联和挂载。核对各机训练入口 `flagscale/train/megatron/train_qwen35.py` 和 Python 兼容入口的摘要、实际加载的 CUDA 与 cuDNN 库、模型维度、分词器、清单和数据文件。前缀从授权输入根解析，拒绝链接或向上跳转。没有授权或输入不符时报告阻塞。
2. 根据现场证据自行选择兼容的整组。首次资源不足可在 60 秒内重查，仍不足四台时暂停，不抢占。每次提交前复核原组，取得全部设备互斥锁，记录 rank 与 UUID 映射。全程沿用同组，必须换组时先核实旧作业结束，再另起实验重建参考和基线。仅凭空闲采样或本地锁不能证明外部使用权。
3. 每轮和每次运行使用独立目录。由 Mac 分别经 SSH 和 `docker exec` 在四个容器启动同一分布式作业，按实际部署使用 `python -m torch.distributed.run`。统一 rendezvous 地址、端口、作业标识和总节点数，各节点使用独立 node rank 和日志，无需容器间 SSH。单次查询等待上限 21,600 秒，超时后核对原作业，四机均确认终态后才能释放锁。
4. 依据现场版本组织参数并核实最终生效值。`--data-path` 按清单顺序传入权重及绝对前缀，缓存写入本轮工作区。确认 `--padded-vocab-size 248320`，避免随切分改变词表。注意布尔选项的反向拼写，包括 `--no-enable-vision`、`--disable-bias-linear`、`--no-gradient-accumulation-fusion` 和 `--no-create-attention-mask-in-dataloader`。核实纯文本 mRoPE 在各阶段收到正确的 `position_ids`，按实际并行实现检查 `CUDA_DEVICE_MAX_CONNECTIONS` 等依赖。
5. 开启逐步日志与吞吐统计（`--log-interval 1 --log-throughput`），关闭评估，确保评估间隔为正且超过本次总步数。记录初始参数的可比证据、每步样本顺序、掩码、有效 token、损失、更新进度和逐卡峰值。跨分片时只核对相同随机种子不足以证明初态等价。

## 测量与交付

- 用可信原始入口建立本轮数值参考。冒烟检查 3 步。短参考、初筛和短试跑预热 3 步、计时 5 步。采样单独运行，排除在速度对照之外。
- 结合显存余量、通信开销和流水线空泡选择起点。一个实测合格的布局即可作为基线 A。后续优化若改变了布局取舍，可改选基线，记录新版本和理由，保留原版证据。初筛时若要比较不同布局，先核实初态、工作量和数值可比，再用同一设备组、相同短窗口的有效吞吐作比较。
- 正式参考、正式对照每次运行和独立复跑均为 10 步。第 1 至 5 步预热，只计时第 6 至 10 步。包括预热在内逐步检查数据、初态、掩码与更新一致性。禁止跳步，损失必须有限，满足 `|loss - reference| ≤ 0.001 + 0.001 × |reference|`。不可比的结果不得作为提速证据。
- 同组、同入口、同工作量与计时边界下，对基线 A 和候选 B 做 AB、BA 两对交替复测。两对复测中分别固定 A、B 的版本，不混用不同版本的结果。报告逐对差值与波动，以短程证据说明结果稳定性和局限。最终版本另建目录独立复跑。
- 报告平均步时、窗口内有效 token 总量除以实际秒数所得的集群 tokens/s、窗口平均单卡训练 TFLOP/s 除以单卡 BF16 峰值 989.4 TFLOP/s 得到的 MFU 百分比、显存峰值、数值误差、卡时和复现命令。无稳定提升时交付合格基线或阻塞证据，不用短筛结果替代正式验证。
