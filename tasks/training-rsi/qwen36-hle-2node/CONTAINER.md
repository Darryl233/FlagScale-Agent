$training-rsi

# HLE 双机 16 卡训练优化 · 容器内启动

请使用内置 `training-rsi` Skill，担任主 Agent。优化 Qwen3.6-35B-A3B 的 HLE 纯文本训练，在相同训练语义和有效工作量下缩短每次更新的耗时，提升集群有效 tokens/s 与 MFU。只评价本轮短程性能。

## 本轮执行边界

| 项目 | 本轮设置 |
|---|---|
| 授权范围 | 只读预检 |
| 当前容器与同组另一端 | <两个端点的身份、授权设备和互斥方式> |
| 另一端的执行通道 | <已授权的进程启动与日志回传方式> |
| 训练环境 | <两端训练解释器、FlagScale 源码根目录和训练入口> |
| 只读输入 | <模型和分词器目录、完整 HLE 索引语料清单及权重> |
| 本轮工作区 | <主会话目录和两端专用的可写目录> |

以上任一占位未填时，仅列出缺失项并停止。默认只读预检。只有授权范围改为允许提交真实训练、采样及工作区内的代码优化后，才执行对应工作。当前端在容器内直接执行，无需 SSH 回本机或嵌套 Docker。不要修改基础环境、抢占其他作业、读取历史实验或访问其他人的目录。

确认两端各有 8 张授权的 H100，核实设备映射、互联、输入一致性、训练入口和工作区归属。执行前取得本轮授权设备的互斥锁，终态明确后释放。用 HLE 纯文本索引数据训练，不恢复逐消息掩码。仅对本轮实验负责。

启用 TrainingRSI 分层研究，单次后台委托超时 120 分钟。
同组不同作业重复报告相同传输调用错误时，自动委托只读核查。
启用同组初筛复核，计时第 4 至 6 步，逐步损失绝对容差 0.001、相对容差 0.001。
同组初筛与正式配对要求双方都声明完整的模型初态覆盖。
主 Agent 引用优化点或指定候选提交训练时，区分候选验证和自由探索。

## 固定训练语义

随机初始化 `seed=233`，不加载检查点。每次更新 32 条长度 8,192 的序列，共 262,144 个 token 位置。逐步核对真实有效 token。下表按框架参数名标明需要保持的条件，**不指定初始并行布局、微批、实现路线或候选列表**。

| 范围 | 要求 |
|---|---|
| 计分必传参数 | `attention_dropout=0.0`、`hidden_dropout=0.0`、`timing_log_level=0` |
| 模型和精度 | `enable_vision=false`、`add_bias_linear=false`、`attention_softmax_in_fp32=true`、`precision=bf16` |
| 长度 | `seq_length=8192`、`max_padding_length=8192`、`max_position_embeddings=262144` |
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
| 批量与优化器 | `global_batch_size=32`、`optimizer=adam` |
| 学习率 | `lr=0.00001`、`min_lr=0.00001`、`lr_decay_style=constant` |
| 衰减与 Adam | `weight_decay=0.1`、`adam_beta1=0.9`、`adam_beta2=0.95`、`adam_eps=1e-8` |
| 裁剪与缩放 | `clip_grad=1`、`loss_scale=1` |
| 数据 | `tokenizer_type=HFTokenizerFS`、`reset_position_ids=true`、`reset_attention_mask=true`、`create_attention_mask_in_dataloader=false` |

所有训练都关闭两项 Dropout。初筛、基线、候选及复跑在每个节点的训练命令中显式传入 `--attention-dropout 0.0 --hidden-dropout 0.0 --timing-log-level 0`，每项只传一次，不能依赖默认值。提交前逐端核对展开后的参数，使用脚本时将这些参数作为显式实参透传。计分前核对 Megatron 实际打印的参数表并留存日志行号。允许仅 rank 0 打印，至少要有一份完整表。字段缺失、重复或任一表与要求不符时，保留诊断记录，修正后重跑，不纳入基线或性能比较。仅诊断和 Profile 可以提高计时级别，耗时不计分。

由主 Agent 自行选择并行布局和微批。对每个布局，用框架实际的数据并行度核实 `micro_batch_size × 数据并行度 × 每次更新的微批数 = 32`，每次更新的微批数必须为正整数。用实际参与不同样本的副本数计算，核对专家并行组和上下文切分，避免重复扣除并行度。检查流水线调度限制及空泡。若布局无法满足条件，调整布局或微批，保持全局批量和长度不变。

## 快速调优与复验

结合显存余量、通信开销和流水线空泡选择起点。一个实测合格的布局即可作为基线 A。后续优化若改变了布局取舍，可改选基线，记录新版本和理由，保留原版证据。初筛时若要比较不同布局，先核实初态、工作量和数值可比，再用同一设备组、相同短窗口的有效吞吐作比较。

| 用途 | 运行步数 | 预热 | 计时 | 全程 token 位置 | 计时 token 位置 |
|---|---:|---|---|---:|---:|
| 布局初筛、候选试跑 | 6 | 第 1–3 步 | 第 4–6 步 | 1,572,864 | 786,432 |
| 正式参考、对照和独立复跑 | 10 | 第 1–5 步 | 第 6–10 步 | 2,621,440 | 1,310,720 |

首次测量后按本轮证据获取可用的 Profile，登记关键路径及覆盖缺口。针对分布式、模型和 Kernel 开展研究。主 Agent 统筹候选、成本预测、实测和证据回传，同一议题交还原研究员继续。采样与计时分开。

对选定的基线 A 与候选 B 在相同双机执行 AB、BA 两对交替复测，每次独立运行 10 步。固定 A、B 的版本。最终版本从交付材料重建并独立复跑 10 步。没有合格候选时复跑基线并说明原因。

## 核验和交付

- 代码候选需核实双机实际加载的模块或动态库路径、版本和摘要，并用调用记录、算子轨迹或等价证据确认目标路径确实执行。区分加载成功、改动生效和整步提速。局部微基准只用于验证机制，收益以真实训练对照为准。
- 交付代码改动时，在 `delivery/patches/` 提供补丁或新增源码、`apply.sh` 和 SHA-256 清单。注明原文件版本及摘要、构建依赖和命令、加载方式、A/B 启动命令及恢复 A 的方法。`apply.sh` 应校验原文件并在新目录重建候选。仅改配置时交付配置差异和复现命令即可。
- 每次运行从相同初态开始，含预热逐步对齐对应参考的样本、掩码、有效 token 和实际更新。禁止跳步，损失必须有限且满足 `|loss - reference| ≤ 0.001 + 0.001 × |reference|`。不可比的结果不得作为提速证据。
- 用计时窗口的实际有效 token 总数除以同窗口总秒数，报告集群 tokens/s、平均步时和逐步波动。用实际模型和路由工作量核定模型训练 FLOPs，额外重计算不计入分子。按单卡 BF16 峰值 989.4 TFLOP/s 计算 `MFU = 窗口集群模型训练 FLOPs / (窗口秒数 × 16 × 989.4 × 10^12) × 100%`。若日志已按相同口径给出窗口平均单卡 TFLOP/s，直接除以 989.4 再乘以 100%，避免重复除以卡数。注明计算口径，无法核实时标记未验证。
- 在本轮交付目录中报告基线和最佳合格方案的绝对性能、显存峰值、数值误差、时间与卡时。保留复现命令、原始日志位置和未验证项。
