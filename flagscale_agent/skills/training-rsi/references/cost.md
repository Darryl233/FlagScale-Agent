# 同一训练任务的方案对比

主 Agent 和 Researcher 都可调用 `measure(action="cost", input="plans/cost.json", log="runs/ref/n0/output.log")`。两个路径都在本轮工作区内。日志需要一张完整的 Megatron 实参表。工具只读取参数和方案，返回每个方案的单步估算及相对第一项的差值。默认只读。显式传 id 可写入 evidence。不会提交训练或决定取舍。

在启动 Agent 前将 `FLAGSCALE_SOURCE_ROOT` 指向受信任的 FlagScale 源码根目录。工具直接调用 [flagscale_memory.py](../scripts/prediction/flagscale_memory.py) 核验过的 AutoTuner 权重与优化器、激活公式。已配置但文件缺失或版本未核验会报错。未配置时仅给出标为 `analytical fallback` 的粗估，核对返回的 `memory_basis` 和 `formula`。

研究者收到本分支的非零回执时，`failure_evidence` 提供核验后的日志位置或公式输入。用 `read_only_query` 核对完整依据。恢复上下文时只给查询入口。自动提供的 `formula_inputs` 只反映打印实参与均衡假设。可直接以同一 experiment 反解和比较补偿方案，实际工作量、峰值与收益仍须另外测量。

## 研究时直接调用

`research(evolve)` 只在当前修订明确带有 `data.cost_request` 时计算。每次传完整请求，旧计算保留在原版本。只更新判断或下一项实验时不会重算。直接引用实际用过的版本，单纯的问题版本接续不计为引用。`cost_study` 由工具填入，独立推导可另存为 evidence。

独立使用 [cost_study.py](../scripts/prediction/cost_study.py) 时，`solve(queries)` 和 `layout_bounds(args, **rates)` 用于推导条件，`screen(request, flagscale_root=..., capacity_bytes=...)` 用于对照。用 `research(stage)` 取出该文件会连同公式依赖一起复制。

1. 提出方向前，用 `measure(action="bounds", observed="measurement/ref@1", model={"rates":{"tflops":200,"activation_gbps":200,"weight_gbps":50}}, id="cut")`。这里用假定单卡有效 TFLOP/s 和 GB/s。省略 rates 仍可比较固定 EP 下的激活与权重带宽比。可用 log 替代 observed，只有本轮计划时可在 model.args 给完整参数。observed 会复核原件，不能同时指定 log 或顶层 args。
2. 对任意研究假设，用 `measure(action="bounds", model={"queries":{"min_overlap_rows":{"shards":2,"flops_per_s":200000000000000,"bytes_per_s":50000000000}}})`。queries 支持下文独立反解的函数名和参数，可一次算多项，单位为 FLOP/s 与字节/s。null 表示无解，unbounded 表示没有有限上界。
3. 有候选后，传 `measure(action="cost", observed="measurement/ref@1", model=下方案例对象, id="screen", sources=["evidence/cut@1"])`。model 可用 input 文件替代。对照结果中的 by_step_ms 按公式耗时升序（相等不分胜负），time_memory_frontier 保留未被时间和显存同时支配的方案。可选 model.capacity_bytes 是单卡容量，over_estimated_capacity 只提示风险。not_comparable 列出不支持或工作量错配项，参照必须可算。所有可算项和未覆盖的代码方案仍可研究。
4. 也可在 research 的 point 或 question 的 data.cost_request 传 bounds 的 model 加 observed，在 candidate 的 data.cost_request 传 cost 的 model 加 observed。结果随该记录一起保存。引用实际采用的版本，使用原 prediction 与提交绑定；不自动把均衡路由的估算复制到每张卡。直接 explore、诊断和仅补丁修改不需要虚构模型输入。

自动摘要的 min_Bw_over_Bx_exclusive 表示，假设固定 EP、每卡持有同量专家权重，替换部分 ETP 为 EGTP 时，权重/激活有效带宽比要严格超过该值才能节省这部分串行通信。包含概率传输。EGTP 仅为假想分片，需核实实现支持。one_ag_min_mbs 只检查一次专家 GEMM 覆盖一次权重聚合。ETP=1 不能再切分时可用独立公式继续研究。排序与条件不会替代实际验证。

当微基准给出了期望的每专家平均行数，传 `measure(action="bounds", observed="measurement/ref@1", model={"target_rows":3000})`。即使 ETP=1，row_bounds 也分别给出固定 EP 时最小微批、固定微批时最小 EP 和两条路线各自能达到的平均行数。示例目标需换成本轮实测依据。null 表示相应单变量变化无解。它只检查均衡路由和整除条件。若提供两种有效带宽，traffic_min_mbs 给出更换分片后节省这部分通信所需的最小微批。

对照时核对 `dropout_rates` 中的 attention_dropout 和 hidden_dropout。显式给出的概率不一致时，候选不进入同工作量排序。双方都缺失的字段显示为 null，不能推断为零。公式未估算 Dropout 算子耗时。仍需另行核实采样种子、实际批次、掩码、更新及计时条件。

对照中的 delta_time_ms 分项保留正负号，相对参照增加的开销为正，节省为负，单位为毫秒。给出容量时，headroom_bytes 为容量减去估算峰值，负数表示要消化的缺口。比较降显存方案时，检查新增耗时会否抵消原有收益。峰值阶段可能变化，不能直接相加各项节省。

跨会话摘要 `signed_delta_ms` 按符号分别汇总通信项（tp、etp、dispatch、dp）和其余项。added 为正、saved 为负，四项相加得到模型的净变化。不要把通信时间当作实测暴露时间。摘要空间不足时通过 read_only_query 查完整分项和速率假设。

若候选排序取决于未知通信速率，可以用 [group_probe 的可选计时](tools.md) 测相关集合操作。记录组成员、消息大小、元素类型、预热与测量次数。全组混合通信的有效速率不能直接当成节点内或节点间的独立带宽。缺乏匹配测量时，可改变速率假设观察次序是否反转。

## 接续已有的计算文件

向主会话交付或在研究报告引用估算时，`measure(action="cost_table", reference="evidence/screen@1")` 直接返回可引用的 Markdown 表格。可选 `variant` 只取指定名称。表格保留原序、输入版本、假设速率、估计步时、原始字节、GB、GiB 和容量余量。旧版会同时标注当前版本，不自动替换数据。该操作只读原有计算，不能用来验证实测。引用多个假设时分别取表，按精确的版本和行名核对。

如果用独立脚本试算后决定引用结果，可以直接复用本轮的输入 JSON。用 `measure(action="cost", input="search/hypo_cost.json", id="screen", sources=["evidence/cut@1"])` 从输入重算。只在确实使用过该反解时引用其版本。对照重算和文件输出，尤其核对公式来源、参照项与有效速率。已提交的作业不能用后来登记的计算充当事前判断。

多方案的研究摘要可能以 `ordered_tradeoffs` 给出按预测步时排列的完整行。每一行同时列出名称、步时、串行通信估算和显存峰值。`serial_comm_ms` 合计 TP、ETP、专家调度和 DP 的公式分项，缺项为 null。实际通信暴露须另行测量。用 `read_only_query` 查完整的增减项、交点与不可比条件。

## 同一条反解用多组条件

用函数名作 `queries` 的键。多个条件放入它的 `cases`，每个名称下都传完整实参。例如比较不同有效带宽对最低行数的影响。

```json
{"queries":{"min_overlap_rows":{"cases":{
  "slow":{"shards":2,"flops_per_s":400000000000000,"bytes_per_s":100000000000},
  "fast":{"shards":2,"flops_per_s":400000000000000,"bytes_per_s":200000000000}
}}}}
```

将上面的 JSON 作为 `measure(action="bounds")` 的 `model`。在 `solutions.min_overlap_rows.cases` 查看各条件的结果，在同级 `errors` 查看不适用或错误的输入。单分片没有权重 AllGather，不适用此反解。可计算但无解的结果仍为 null，无上界为 `unbounded`。全部条件无效时调用失败。只改变 EP、ETP 时可以直接用 `expert_storage.layouts` 给布局命名。

如已结算的布局超出公式范围，仍可用 `measure(action="bounds", experiment=作业名, model={"queries": ...})` 将独立求解与本轮回执关联。`layout_unavailable` 说明哪部分无法估算，`solutions` 只基于显式查询参数。例如流水线并行时，按实际阶段分别提供该段的路由专家层数 `local_layers` 和 `expert_ranks`，不要把全模型层数和全局卡数直接代入。分段未知时注明假设。回执链接仅提供来源，无法证明假设正确或整步可行。

## 对照本轮已跑过的布局

先核对预测使用的参数是否真的传到了训练。作业完成后可直接调用

```python
measure(action="cost_inputs", experiment="trial", variant="idea", reference="evidence/screen@1")
```

指定原预测版本和准确行名。也可将 reference 换成 `input="search/scenarios.json"` 或内联 model，提供包含完整 args 的输入。无 variants 时行名为 reference。文件只代表读取时的内容。

对已登记的版本，`source.recorded_before_attempt` 表示登记时间早于提交，`source.direct_attempt_input` 表示提交直接引用了这一版。内容相同的另一个版本不算直接引用。间接引用需沿方案或预测的来源继续查。判断模型是否改变了选择，还要核对当时比较的具体变体和取舍理由。

只读检查同样适用于有完整参数表的失败作业。查看 differences、workload_differences、未打印或未指定的字段，以及未核验的实现选项。布局相同仍可能存在融合开关差异。先核实差异，再解释性能或显存偏差。

`measure(action="cost", experiment="base", model={"hardware": rates, "variants": {"base": {}, "retry": {"experiment": "retry"}, "idea": {"args": {"micro_batch_size": 2}}}})`。将作业名换成本轮实际 ID，rates 为同一组速率假设。也可把基准换成 observed 测量引用。仅在原生工具中使用 experiment，独立脚本可重放展开后的 inputs。

每个引用的作业都核验全组回执和输出，读取完整实参，不能在同一行覆盖设置。字段缺失或原件损坏时不借用参照填空。工作量不同的项列入 not_comparable。printed_basis 和 printed_variants 中的退出码及 CUDA OOM 日志行号用于核对反例。公式不会自动推断网络路径、补丁或真实工作量，也不因显存估计低于容量而推翻现场报错。不要把这些模型输入当成模型指导了当时提交的证据。

对照中 `screen.oom_vs_headroom_bytes` 只列出能计算、且同一执行端同时有非零退出和带 rank 的 OOM 异常的实参行。数值是预计剩余字节，未传容量时为 null。正值表示模型预计有空间，但现场仍报错。用 `nonzero_oom_rank_labels` 与原始回执检查异常发生的阶段、负载与统计口径。单独的分配器告警不算。假设方案不继承失败，排序不因告警或异常自动变化。

若已有同一参考下的逐步测量，传精确测量版本，直接核对公式估算与实测范围。例如

```python
measure(action="cost", observed="measurement/base@1", model={
    "hardware": rates,
    "variants": {"base": {}, "run": {"observed": "measurement/trial@1"}, "idea": {"args": {"micro_batch_size": 2}}},
})
```

工具重放两份测量，只接受直接以顶层 observed 为数值参考的当前版本。看 `observed_variants` 中的核对范围、缺项和失败步骤。即使两份作业的模型输入相同，初态和数值结论也可能不同。公式排序保留原样，未实测的假设不继承其他作业的结果。只需试算打印配置时用 `experiment`。

### 按打印实参重排同一批候选

如果假设的融合开关、切分或其他参数与现场不同，可以保留原文件，用实际作业的参数表重新计算。先确认首行是空参照 `{}`，其余各行只写相对参照有意改变的字段。例如

```python
measure(action="cost", experiment="trial", input="search/scenarios.json",
        use_printed_base=True, id="screen_on_trial")
```

该选项整体替换原文件的 `args`。硬件速率、容量假设和各行显式改动保持原样。也可在 candidate 的 `data.cost_request` 里传同名字段。核对 `base_check` 及各行覆盖项，尤其注意名称沿用了原标签，显式改动仍可能覆盖某个实参。参照作业的 OOM 只关联到这条参照。新排序用于判断原先的选择是否依赖某个假设，不调整模型系数，也不能跨工作量计算加速比。

### 跨机带宽会不会改变排序

已有一组候选时，主会话与研究者都能用精确的成本版本复算同一组。只传要变化的假设。下面用一条假设速率演示，数值由研究者按问题选取。

```python
measure(action="cost", reference="evidence/screen@1",
        model={"hardware": {"inter_gbps": 20}}, id="slower_link")
```

省略 `id` 只读。登记时新证据直接引用原版本。原始参照、候选顺序、参数、实现选项和未指定的假设不变。可选 `model.capacity_bytes` 指定整卡字节预算。查看 `sensitivity` 中的上组硬件、容量与排序，对照本次 `hardware`、`screen` 与具体行。一次改变多项只能说明联合影响。原件已有的 OOM 和数值限制仍适用，复算不会重读训练日志或把预测变成测量。若公式或环境已变，重新建立可比较的一组。改候选、工作量或实参来源时另作普通 `cost`，通过 `sources` 引用前一组。

多机方案相对首项存在正的交点时，`cost` 在对应行给出 `inter_break_even`。只改变两者共用的有效跨机带宽 B（GB/s），候选减参照的步时差为 `delta_fixed_ms + delta_link_bytes / (B × 10⁶)`。链路字节计入跨机 EP 和模型中按跨机计费的 DP。其他项含启动延迟保持不变。`gbps` 为两者等时的 B，`candidate_faster` 为 above 时高于交点才更快，below 时低于交点才更快。用交点两侧的 `hardware.inter_gbps` 复算可验证方向。

交点只表示串行通信模型的敏感性。实际暴露、不同拓扑、链路争用与显存可行性仍需独立验证。此项不改变给定带宽下的排序。

## 没有日志时核对 MoE 常驻量

初筛前即可调用 `measure(action="bounds", model=下面的对象, id="resident")`。这些值仅作示例。每次比较保持同一流水段和相同状态口径。

```json
{
  "queries": {
    "expert_storage": {
      "experts": 64, "hidden": 1024, "intermediate": 512, "swiglu": true,
      "local_layers": 12, "expert_ranks": 8, "weight_bytes": 2,
      "grad_bytes": 4, "optimizer_bytes_per_param": 12, "distributed_optimizer": true,
      "budget_bytes": 4294967296,
      "layouts": {"x": {"ep": 4, "etp": 1}, "y": {"ep": 4, "etp": 2}}
    }
  }
}
```

expert_ranks 是 EP × ETP × 专家 DP，local_layers 仅计本段含路由专家的层。grad_bytes 与优化器字段可省略，缺省分项不计入 subtotal_bytes。optimizer_bytes_per_param 含主权重和状态，启用 distributed_optimizer 时按专家 DP 均分。budget_bytes 只填留给所列分项的空间，提供时按固定 EP 反求满足预算的最小 ETP，并同步重算专家 DP。无解返回 null。未计入共享专家、路由器、其他模块、激活、缓冲和分配器成本。不能据此确认训练可运行，实际支持的拆分方式和分片组要另核。

`expert_storage.basis` 列出本地层数、参与进程数、所含分项和可选预算。按布局名读取 `subtotal_GiB`。有预算时，`within_component_budget` 以整数原始字节判断所列分项是否超限。它不能判断训练能否运行。传输速率用 GB/s，容量展示用 GiB，1 GiB 等于 2³⁰ 字节。

## 复用试算文件

已有输入文件时可以把计算直接附在研究对象上。question 和 point 使用反解输入，candidate 使用方案对比输入。例如

```python
research(action="point", id="cut", data={
    "title": "专家分片的常驻显存约束",
    "cost_request": {"input": "search/bounds.json"}
})
research(action="candidate", id="joint", sources=["point/cut@1"], data={
    "title": "重算与并行布局", "changes": "比较不同重算粒度的耗时和显存",
    "cost_request": {"input": "search/plans.json"}
})
```

文件内容是原始请求对象。需要使用实参时，将 experiment 或 observed 与 input 并列传入 cost_request。内联参数与文件二选一。账本保存文件的 SHA-256、解析后的输入、顺序、计算结果和来源，之后修改文件不影响原版本。只在该计算确实支撑本次取舍时引用它。手写摘要和输出文件无法代替原始请求。

## 交接和复核

训练中断但打印了实参表时，先独立核查失败原因。可以用 `measure(action="bounds", experiment="run1")` 看静态约束，或 `measure(action="cost", experiment="run1", model=对照, id="retry_cost")` 比较恢复方案。experiment、observed、log 三选一。experiment 从已结算的原生作业核验两端或多端回执、命令和日志摘要，要求打印参数表的端点给出一致的建模实参。可传给 data.cost_request。printed_basis 保留退出码与作业、终态版本。首项保持空参照。公式只能描述打印出的配置，不能把失败作业当作实测基线，不能以估算峰值证明发生过 OOM。

用 `research(action="decisions")` 查看 cost_history。automatic 只列含可用反解条件的测量。recorded 按版本列出已入账计算及直接引用者，未登记的只读调用须另查会话。submission_bindings 要求提交显式指定计算所在或直接引用计算的候选、预测版本。仅引用同一问题、同一测量或同名新版本都不能替代该绑定。printed_basis 只追溯提供实参的作业和回执，即使作业失败也可能存在。bound_receipts 按显式绑定的提交查终态及直接关联的测量，空对象表示没有可见的对应回执。若有 observed_replaced_by 或测量 replaced_by，先复核修订版本。选取理由、实现命中与收益另查原始记录和同条件实测。

## 方案文件

所有方案共用一组硬件参数。以下速率仅作示例。假定参照没有重算，每卡微批为 1，翻倍后全局批量仍可整除。

```json
{
  "hardware": {
    "devices_per_node": 8, "tflops": 100, "hbm_gbps": 1000,
    "intra_gbps": 200, "inter_gbps": 25,
    "launch_us": 10, "chunk_us": 1, "collective_us": 10
  },
  "variants": {
    "reference": {},
    "larger": {"args": {"micro_batch_size": 2}},
    "larger_replay": {
      "args": {"micro_batch_size": 2, "recompute_granularity": "selective", "recompute_modules": ["moe_act"]}
    }
  },
  "details": true
}
```

- 每项 `args` 从同一底稿独立覆盖。更换布局时同时改 TP、序列并行、DP、EP、ETP 等关联参数。顶层 `args` 可以补充或覆盖日志。省略日志时用顶层 `args` 提供完整的带类型参数，支持字段见 [cost_model.py](../scripts/prediction/cost_model.py) 的 `FIELDS`。保留相同模型、全局批量、序列长度与设备总数。工具不验证初态、数据、损失与实现命中。
- `tflops` 为单卡有效 TFLOP/s。三个 `gbps` 字段均为每卡有效 **GB/s**，按十进制字节。三个可选启动项分别为单次专家 GEMM、重排片段、集合通信的微秒开销，缺省为零。没有测量时可变动假设再算一遍，看排序由哪些假设决定。
- `details` 展开 `time_ms`、通信字节、专家矩阵形状、显存分阶段估算及原始 FlagScale 结果。负的 `delta_ms` 表示估计更快，负的 `delta_bytes` 表示估计更省显存。读两项的绝对值和差值，尤其检查组合优化改变了哪个峰值。
- 在独立环境用 `research(action="stage", modules=["cost_model"], directory="search")` 暂存三个文件。在返回目录内运行 `python3 cost_model.py --flagscale-root /path/to/FlagScale < /path/to/cost.json`，此时输入须含顶层 `args`。

## 公式与适用范围

[GTP](../scripts/prediction/gtp.py) 计算 MLP 形状、FLOPs 和流量。专家耗时取计算量除以算力、访存量除以带宽两者的较大值，再加启动开销。通信按各链路字节数除以带宽，加集合通信启动开销，串行计入整步。假定路由均衡、rank 连续排布。显存取损失和专家两个阶段的较大值。

通常只需传 `args`。若实现改变了工作量，可在方案的 `options` 中声明下列变化。

| options 字段 | 作用 |
|---|---|
| bf16_rs | 假设专家输出 ReduceScatter 和对应反向 AllGather 传 BF16。需单独确认补丁分支与精度 |
| loss_chunk_size | 未融合交叉熵按序列维分块的位置数。仍物化完整 BF16 logits 和反向梯度，另计每块 FP32 工作区和一遍 softmax 重建 |
| hierarchical | 双机 TP=ETP=1、EP 覆盖全部卡，先成对交换再机内分发 |

未融合交叉熵的 `bounds` 返回 `loss_chunk_bound`。假设序列长 S、分块长 C，完整 BF16 投影和反向梯度同时驻留，重建一块 FP32 工作区。按每个批次样本和每个本地词表项计算，存储由 6S 字节变为 4S + 4C 字节。只有 2C < S 才减少这部分存储。其他阶段仍可能决定整步峰值。

`cost` 的 `loss_storage` 分开报告 FP32 工作区、同时驻留的 BF16 张量以及相对整段实现的字节差。打印了 `chunked_cross_entropy=True` 时，`chunked_ce_flag` 只说明配置意图。核对真实调用路径，用 `options.loss_chunk_size` 显式模拟上述实现。未指定时按整段估算。

当前覆盖 PP=CP=1、各层均为 dropless alltoall MoE、BF16、无 MTP，支持无重算、full 的 uniform/block 与 selective 的 moe_act。模型未计入不同形状的实际执行效率、通信重叠、线性注意力内部递推和基础损失 Kernel 耗时。低于容量仍可能 OOM。

将值得验证的条件和估算按[预测与提交用例](native.md)绑定到候选。用实际测量核对差值，尤其留意小于步间波动的变化。需要定位等待和对象存活时另查[关键路径](dependencies.md)及 `measure(action="memory")`。

## GTP 独立反解

用 `research(action="helpers", module="gtp")` 查看签名，或用 `research(action="stage", modules=["gtp"], directory="search")` 单独导出。在返回目录内可直接 `import gtp`。这些函数使用每卡有效 **FLOP/s 和字节/s**。以下速率为假设值。

```python
import gtp

rows = gtp.min_overlap_rows(shards=2, flops_per_s=200e12, bytes_per_s=50e9)
mbs = gtp.min_mbs_for_rows(rows=rows, tokens_per_sample=4096, batch_per_replica=4,
                           experts=256, topk=8, ep=8, etp=1)
assert (rows, mbs) == (2000, 2)
```

| 问题 | 函数与边界 |
|---|---|
| 如何切分计算与权重 | `optimal_tp` 给出固定每卡 token 数时的连续解。`optimal_etp` 固定 EP 和 `group_size = ETP × EGTP`，按 `expert` 的激活、概率、权重和梯度流量返回所有并列最优 ETP。EGTP 为组大小除以 ETP |
| 一次 GEMM 能否覆盖一次权重 AllGather | `min_overlap_rows`、`min_overlap_bandwidth`、`max_overlap_shards` 分别解最低平均行数、最低带宽和最大分片数。分片上界 1 表示无法覆盖多卡聚合，`math.inf` 表示公式没有上界 |
| 如何达到每专家目标行数 | `min_mbs_for_rows` 取 `batch_per_replica = GBS / DP` 的最小可行因数。`tokens_per_sample` 是分发前每卡每样本的位置数。`min_ep_for_rows` 用整个微批的每卡 `tokens`，传入 `expert_ranks` 时同时检查 EP、ETP、EGTP 的乘积能否整除可用卡数 |
| 什么时候传权重更省时 | `min_mbs_for_weight_transfer` 比较整步激活流量和每微批重复的权重流量。仅传入两种路径有差异的部分，按各自带宽求严格省时的最小合法 MBS |
| 放得下多少分片与预取视图 | `min_shards_for_memory` 反解单个 TP 切分后矩阵的常驻分片数下界，`shard_rows` 核对对齐后的每片行数。`prefetch_bounds` 分别给出单次传输所需提前块数、剩余显存可容纳的额外视图数和串行链路能否跟上每块计算 |

无可行微批、EP 或单矩阵存储方案时返回 `None`。连续 TP、单次聚合覆盖比和分片对齐分别来自 [GTP 式 3、4][gtp-3-4] 与 [式 5][gtp-5]。其余边界由流量、均衡路由和等长计算块假设推导。它们只衡量对应分项，未验证框架支持、整步提速或峰值显存。

[gtp-3-4]: https://arxiv.org/pdf/2611.32057v2#page=6
[gtp-5]: https://arxiv.org/pdf/2611.32057v2#page=13
