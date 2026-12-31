# 初态标识与参数覆盖

`measure(action="training")`、`preview` 和 `verify` 返回 `scope.initial_identity`。先看 `observed` 和 `reference` 两侧，再用 `evidence.initial_identity` 和 `evidence.reference_initial_identity` 查采集方法、阶段和来源行。

| 字段 | 能确认的事实 |
|---|---|
| `verification=id_only` | 已逐步比较 ID 字符串。是否相同还需看 `mismatched_fields` 和 `failed_steps`。 |
| `verification=not_compared` | 本记录没有比较初态 ID。缺少 ID 时另见 `missing` 和 `reference_missing`。 |
| `unknown` | 覆盖未知。仅有 ID 的既有日志属于这一类。 |
| `sampled` 或 `partial` | 抽样或覆盖有缺口。任一侧有此标记，配对只用于诊断。 |
| `full_declared` | 采集端自述覆盖完整，工具未核实整模型参数清单或等价性。 |

## 在已有采集端补充范围

在一次作业中由一个报告者额外输出一次可选标记。全局 `update` 或 `replica_microbatch` 仍须携带每步实际观察的同一 `initial_id`。标记不填补缺失的 ID，也不改变原有工作量、数值和计时检查。

```python
# 示例为按 rank 汇总的本地参数前缀抽样。按真实实现填写阶段和方法。
emit(
    "initial_identity",
    initial_id=recorded_id,
    scope="sampled",
    phase="first model provider return",
    method="first min(64,N) values per local parameter, FP32, global rank order",
)
```

- `phase`、`method` 和 `initial_id` 必填。未知覆盖可省略 `scope`。不在单个更新内写 `initial_scope` 或 `initial_identity`。
- 可选 `inventory_id` 引用本轮待核实的参数清单。可选 `observed_numel` 和 `total_numel` 分别表示同一范围内的实际覆盖和总元素数，避免重复计算副本或重叠分片。无法计算的计数留空省略。已知覆盖为零或覆盖小于总数时至少标明部分覆盖。两数相等不能证明全量覆盖。
- 计数矛盾、重复标记、标记与逐步 ID 冲突时会报错。用原始日志和 `source` 的端点、行号复核。日志流标签无法直接证明全局 rank。
- 跨并行布局核对时，局部形状、参数遍历次序或 rank 顺序均可能改变 ID。必要时用 [通用测量工具](native.md) 的 `measure(action="parameters")` 检查相同阶段、逻辑坐标和副本上的分块。逐张量检查 `coverage[].full_tensor_compared` 及 `rows[].different`，再独立核对清单完整性、加载与同步时点、原始 dtype 和字节。遗漏的参数无法从已列张量反推。

## 读配对结果

`status=checked` 与 `workload_complete=true` 仅说明既有检查通过、所需字段齐全。显式抽样或部分覆盖时使用 `measure(action="pairs", diagnostic_only=true, groups=...)`，仍须满足已有的工作量、数值及配对条件。保留步时差和 `equal_work_throughput_gain_percent` 算术值，后者按工作量相同的假设折算。诊断不会登记正式比较。

旧日志可用新解析器重新测量。已入账回执仍须按原解析器指纹重放，版本不同时按原流程重新测量。

## 同一分片布局下的全组实测

同一实现复跑或替代实现保持分片映射不变时，可用 research 的 stage 暂存 `measurement/ranked_identity.py` 和 `measurement/observations.py`。先核对全部模块分块、注册参数和 buffer 的覆盖，以及框架尚未物化的参数。初始值和副本同步完成后，在首个更新之前、计时之外由整个默认进程组按相同顺序调用一次。

```python
m = ranked_identity.initial_marker(
    model, layout=layout_label, world_size=expected_world_size,
    device=collective_device, full=verified_all_model_chunks,
)
if torch.distributed.get_rank() == 0:
    observations.emit(**m)
initial_id = m["initial_id"]  # 每次更新都传入这个全组标识
```

model 为本 rank 的模块或顺序固定的模块列表。layout 用全组相同的分片映射标识，重复运行时沿用相同描述，不能用作业号代替。device 要能在当前后端参加集合通信。工具按块读回每个已登记张量，核对类型、形状、名称、分片顺序和字节。各 rank 只交换定长摘要。无完整组或有一端读取失败时不生成标记。未显式声明覆盖完整时为 partial。

该方法不核对优化器、随机数、未登记状态等。摘要不同可能来自改名、buffer、布局或分片变化，不能推断逻辑权重不同。两个摘要相同也只能说明已核对范围一致。不同布局用下节的逻辑分块。

## 从公共逻辑分块生成一侧标记

`parameter_identity.initial_marker(inventory, observations)` 允许从实测的分块生成单次运行的标记。先独立列出本轮应核对的完整逻辑张量。每项用 `tile` 表示，起点全零，shape 等于 global_shape。按真实切分求两种布局共同的分块计划，逐片 `capture_shard`，在计时外汇合本次执行的所有分块。各逻辑副本由采集方明确指定，不能把物理 rank 当作跨布局的逻辑身份。

```python
marker = parameter_identity.initial_marker(inventory, observed_tiles)
# 在每步实际更新记录中使用同一 marker["initial_id"]。整次运行只由一个报告者另发一次范围标记。
observations.emit(**marker)
```

只调整分片归属或分块返回顺序，采用同一逻辑分块计划和相同数据时 ID 不变。不同分块计划不能直接比较 ID。同名同副本分块重复、重叠、越界和存储格式冲突都会报错。缺少计划内的张量或区域会标为 partial。元素计数按清单内的逻辑副本分别累计。完整覆盖也只说明满足声明的清单，不会证明是否遗漏了模型中的张量。不得依照实际采到的样本反推完整清单。

## 在固定布局核对注册对象

把首个真实训练步收到的所有模型块按实际顺序交给 `ranked_identity.registered_coverage(model)`。它按块核对注册树与参数、缓冲区迭代器，按对象身份去重，报告遗漏、额外对象、重名或不支持的张量。返回的 matches 只涵盖传入的块。仍须按实际布局独立核实每个 rank 的模型分片、预期层、输入和输出模块以及采集阶段。保留各 rank 清单。覆盖无法确认时将该 rank 的 full 设为 False，整个 WORLD 仍须共同调用一次 initial_marker。任一 rank 声明不完整，整体为 partial。读数不能证明优化器、随机数状态或未注册的内部状态等价。
