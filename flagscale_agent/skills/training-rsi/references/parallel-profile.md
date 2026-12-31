# 大规模 Profile 构图、回放和按需查询

三个工具各自独立。`profile/parallel_graph.py` 生成分片索引和二进制依赖图，`prediction/parallel_replay.cpp` 计算全局最长路径，`profile/profile_query.py` 只读查询。可在有数据的机器保留图，只将选中的结果传回控制机。命令示例的 `s` 指向本 Skill 的 `scripts`。输入、输出目录、并发数、保留的证据和查询条件由调用方选择。

## 准备采集接入，无需用卡

主 Agent 和同一调查的后续委托可在上下文快照、research 的 handoff 中看到 profile_attachments，主 Agent 也可查 workflow。用 research 的 get 读指定版本，核对本轮源码与待定参数。要接续其他调查，派发时在 constraints.sources 中明确引用附件版本。附件不新增提交权。

若选择采集，在独立的 profile 作业 sources 中带上准备记录，分析时引用该作业的 settled 回执。profile_intents 和 cited_in_analysis 只陈述引用关系。即使作业正常退出，有框架计时、没有单步事件也不能视为采集完成。自动分工会区分采样作业退出和后来实际登记的构图或回放证据。

若当前训练循环通过模块级 Python 函数执行一次完整更新，研究者可把接入准备好再交回。以下示例假设实际调用传入从 0 起的 iteration，日志从 1 起。偏移量需要独立验证。输入是本轮本地保存的实际源码，directory 是已有可写目录。

~~~json
{"action":"prepare","input":"search/train.py","function":"train_step","directory":"search/worker","step_parameter":"iteration","step_pair":[0,1],"sources":["attempt/a@1"]}
~~~

工具仅解析源码，核对无装饰器的同步顶层函数、形参和摘要，保存 JSON 接入描述，暂存整套采集与回放工具。返回 evidence 引用、binding_file、binding_sha256、bundle 和 artifacts。函数或入口随补丁改变时重新生成。step_pair 表示同一更新的实参和日志编号，工具计算固定差值，也可直接指定 step_offset。若两者都给出必须一致。步号来源不确定时省略这些字段，在采样进程中传入经核实的 read_step。prepared_only 仅表示本地准备，不能证明触发、覆盖或已采集。无法定位单步边界时不要把整个训练函数当作单步。

主 Agent 选择是否激活。只在获准的独立采样作业中部署 artifacts。核对身份和摘要后，将 bundle 加入导入路径，在循环查找的实际位置绑定。所有 rank 都需先取得真实全局 rank，活动、同步、运行号、步号与范围由本次调查决定。

~~~python
import hashlib, json
from pathlib import Path
from trace_markers import bind_step

raw = Path(binding_file).read_bytes()
if hashlib.sha256(raw).hexdigest() != expected_binding_sha256:
    raise ValueError("unexpected step binding")
loop.train_step = bind_step(
    loop.train_step, json.loads(raw), directory=capture_dir, run=attempt_id,
    target_step=target_step, rank=global_rank, ranks=sampled_ranks,
    activities=activities, synchronize=synchronize, defer=True,
)
~~~

绑定时核对运行函数名称、文件、行号和源码摘要。仍需检查真正调用点和各 rank 的采样回执。动态分派、编译函数、装饰器或其他边界可直接选用下文的低层挂钩。

## 一次采集、构图与回放

若已有明确的单步入口，暂存后可按返回的 `quick_start` 使用 `trace_markers.wrap_step`，传入实际更新号读取函数、目标更新、采样进程和活动清单。确认替换的是循环真正查找的函数。未选中的 rank 直接执行原函数，其他步骤只检查编号。检查原始日志中的更新是否跳过，钩子只标识所执行的调用。多机作业还有后续同步时可传 `defer=True`，训练退出后再处理。若没有对应的单个函数，使用下面的上下文管理器选择边界。

在获准的独立 Profile 作业中，把一次更新放进 `trace_markers.profile_step`。用 `research(action="stage", modules=["profile_step"], directory="search")` 一次暂存采集钩子、依赖提取器、构图、查询和 C++17 回放源码。把返回的整个目录投送到授权位置，核对摘要并加入本次进程的导入路径。作业仍由原提交者通过 experiment 提交，类型用 profile。此接口不启动训练。

```python
from contextlib import nullcontext
from trace_markers import profile_step

# 每个 rank 调用同一个训练入口，只有选中的更新和参与者开启采样。
sample = step == target_step and rank in sampled_ranks
scope = profile_step(
    capture_dir, run=attempt_id, step=step, rank=rank, ranks=sampled_ranks,
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    workers=workers,
) if sample else nullcontext()
with scope:
    train_step()
    if sample:
        torch.cuda.synchronize()  # 按实际设备和更新末端确定同步边界
```

- 各参与者使用同一个全新共享目录、运行编号、真实更新号及全局 rank 清单。不要嵌套 profiler，采样和回放时间不计入正式成绩。仅需主机与设备时间线时沿用默认值。需要张量执行记录加 `tensors=True`，需要 CUDA 同步证据且版本支持时加 `cuda_sync=True`。已确认的层、张量和消息标识可用[范围标记](dependencies.md)补充。
- 每个 rank 成功导出后发布 `rank-N/ready.json`。看到完整清单的进程中只有一个取得 `replay.claim` 并同步执行 `profile_step.py`。不插入集体通信，不等缺席的 rank。使用同流串行和同线程非重叠发射边，保留可核对的张量、通信、流水线及跨流证据，按下文规则报告缺口。并发数默认 1，可按内存指定 workers。重叠裁剪只在显式开启 `clip_overlaps=True` 时生效。
- 只有 `analysis/summary.json` 表示回放完成。用其中的 graph 和 replay_dir 查询路径、余量和依赖。category_counts 是原始归一化事件类别计数，包括未进入图的外层区间。核对 kernel、cuda_runtime 等类别的实际采样范围、缺口、层标记覆盖和回放误差。需要对照可传 `measured_ms`，取同条件无采样的独立测量。采集器的 Trace 外层区间仍可查，未关联时不计入计算路径。

### 延后构图或重试

当后续更新还需跨卡同步、构图可能长时间占用训练进程、各机目录独立或采集端没有编译器时，各端统一传 `defer=True`。作业退出后在授权机器汇齐原始 rank 目录，按下例一次完成构图回放。失败重试用新的输出目录。worker 数、步时和 rank 需换成实值。原始文件和中间数组可能很大，预留本地临时空间及输出盘空间。

```bash
python3 "$bundle/profile_step.py" "$capture_dir" "$new_output" --ranks 2 7 --workers 2 --measured-ms 123
python3 "$bundle/profile_query.py" "$new_output/graph" events --replay "$new_output/replay" --path --sort position --limit 10
```

本轮本地工作区可直接调用 `profile(action="step", input="sample", output="review", ranks=[2,7], workers=2)`。输入是上述带回执的目录。缺 rank、混步或混用运行编号时保留原件，核对来源。没有回执的旧轨迹用下文的分片接口。

## 从采集到分片

使用[依赖提取说明](dependencies.md)中的同一次启动、同一步、不同 scope 的事件文件。每个文件可独立转换、提取发射、等待和张量关系，各 Rank 之间可以用环境的进程池并发。构图也接受单个分片。不需要把所有 Rank 的事件合成一个 JSON。

- `trace_events.py --window-label LABEL` 要求恰好一个同名 Chrome `user_annotation`。只取起始时刻位于该半开区间的其他事件，保留原始数组下标。不会截断跨界事件，须核对采样覆盖。
- `--serial-streams` 默认拒绝同流重叠。在有证据支持串行语义时，可同时传 `--clip-overlaps audit.json`，把前一事件结束点截到后一事件起点。新日志记录两端 ID、原始起止和重叠量。完全包含、起点相同或已有日志时拒绝处理。保留原件，报告处理量。
- 层号可来自原始 `layer`、`layer_id`、`Layer`、`Layer ID`，或显式 `--annotations` 中的 `{"scope:123":{"layer":"block.7"}}`。也可用 `mark(on="device", layer="block.7")` 关联唯一设备活动。缺少观测时不根据名称、序号或出现次数猜层号。
- 一个模块发射多个 Kernel 时，单步采样期间用 `with mark(on="module", layer="block.7"):` 包住真实调用。对 PyTorch eager 模型也可用 `with module_ranges({"block.7": block}) as counts:` 包住采样步，临时包装所选模块的 `forward`，退出时还原。两个接口均从 `trace_markers` 导入。传入互不嵌套的模块，核对各名称的实际调用次数。仅在独立采样中使用。
- 直接给 `profile_step` 传 `modules={"block.7": block}` 即可启用上述包装。模块来自运行参数时给 `wrap_step` 传 `read_modules`，它只在选中的更新上接收原函数参数并返回名称到对象的映射。各 rank 的 `ready.json` 包含 `module_calls`。其 `sampled_scope_ns` 记录进入采样上下文之后到退出之前的本地墙钟跨度，含采集开销和调用方在范围内的同步，排除导出。构图摘要按 rank 保留跨度，交接回执提供数量和范围。它们不能直接充当全局时间或独立未采样基准。
- 只有完整落在同一进程、同一线程范围内且能唯一关联设备活动的发射才继承层号。设备执行可晚于范围结束。查 `events --layer block.7` 并用 `detail.evidence.module_binding` 中的 `marker`、`launch` 回查原始范围和调用。嵌套、关联歧义、已有冲突会留下缺口。跨线程、独立反向计算和未插桩模块不补标签。摘要 `labeled_layers` 统计带层标签的事件条数，层数及路径覆盖另用 `group --path --by layer` 查询。
- 生成本地报告时只给对应分片的事件数组。集合通信与流水线报告要覆盖同一批分片。`--workers` 可让两个跨卡提取器分进程读取各个分片，只合并有相关标记的事件。进程数要结合单分片的解析峰值、可用内存和本地临时空间确定。

下面以两份已经归一化的文件为例。需要张量执行记录时在对应的 `tensor_dependencies.py` 调用中另加 `--execution SCOPE FILE`。不需要的提取器和对应报告可以一起省略。

```bash
p="$s/profile"
for part in a b; do
  for relation in launch stream tensor; do
    python3 "$p/${relation}_dependencies.py" "$part.json" > "$part-$relation.json" || exit 1
  done
done
python3 "$p/collective_dependencies.py" --workers 2 a.json b.json > collective.json
python3 "$p/pipeline_dependencies.py" --workers 2 a.json b.json > pipeline.json
python3 "$p/parallel_graph.py" --workers 2 --output graph --serial-launches \
  --shard a.json a-launch.json a-stream.json a-tensor.json \
  --shard b.json b-launch.json b-stream.json b-tensor.json \
  --report collective.json --report pipeline.json
```

每个 `--shard` 先列单一 rank、单一 scope 的事件数组，再列该分片的本地报告。多个 scope 采用 `scope:下标` 作为唯一 ID。每个 `--report` 是针对所有输入文件生成的共享报告。开启 `--serial-launches` 时发射证据须放在各自分片内，仅连接同一主机线程中不重叠的发射。跨卡关系无需主机间时钟对齐。可用 `--ranks 0 1` 等实际清单核对完整性。没有清单时只能说明观察到了哪些 Rank。

构图工具核对运行、步号、事件标识、引用和报告的输入摘要。旧报告没有 `inputs` 时，可先独立核实来源再显式传 `--allow-unbound`。该选项不跳过摘要不匹配。`overview` 会标明缺失摘要的报告数。图目录必须是新路径，成功后含 `manifest.json`、只读查询所需的 SQLite 分片、图布局及回放文件。保留整个目录，勿混用不同运行的文件。工具在本机临时目录构建数据库，发布后不得并发修改。归档时保存图标识和输入摘要。

## 回放

```bash
c++ -O3 -std=c++17 -pthread "$s/prediction/parallel_replay.cpp" -o replay
./replay graph observed --workers 2
python3 "$s/profile/profile_query.py" graph overview --replay observed
```

使用小端机器，C++17 标准库须支持 filesystem。编译一次即可多次使用。`--workers` 控制并发读取，受限系统拒绝创建线程时可用主线程。全局按拓扑顺序计算，包含跨分片约束。起点到完成点的代价为事件耗时，其他边为零。时间单位为整数纳秒。当前二进制格式以无符号 32 位数表示节点和边偏移，超范围需改用更宽格式。读取长度错误、环、未知索引或溢出会报错。结果写入新目录，保留 `result.json`、`timing.bin` 和 `path.bin`。

- 默认以全部纳入的工作完成为终点。`--sink IDX` 可重复指定最终更新。`--zero IDX` 和 `--cost-ns IDX NS` 可重复设置反事实耗时。`IDX` 是查询结果中的全图 `idx`，仅对同一个 `graph_id` 有效。保留原依赖，重新计算每条路径，`savings_ms` 等于未改动的回放耗时减去新耗时。改变依赖时另建图。
- `--measured-ms MS` 只用于对照，`delta_ms` 是原回放减实测，`replay_error_ms` 是绝对误差。使用同一工作量和计时边界。不要把导出文件时间并入采样步。调度空隙、同步缺口、未观测的争用会影响结果。
- `--path` 对应一条最长路径经过的工作边。异步操作的开始或完成可能在路径上，只有实际经过耗时边才计入该事件。`slack_ns` 表示在当前图中该段工作可增加多少耗时而不拖慢终点。其他路径也可能有零余量。与指定终点无关的工作余量为空。`finish_ns` 可包含远端贡献的等待时间。`cost_ns` 是本次回放使用的工作成本。

### 一条可核查的路径样本

`profile(step)`、`profile(replay)`、`overview --replay` 和采集端 `analysis/summary.json` 都给出 `path_sample`。原生工具的分析回执也保存该样本。单独调用 C++ 回放后，使用 `overview --replay` 查询。以同一个 `graph_id`、`run`、`step` 为准。

- `work` 取路径上首次跨 rank 的相邻工作 ID。无切换时仅列第一项。按 `events` 中的 `idx` 或事件 ID 查原件。标签超过 96 字符时显示前缀，标识过长则只给 `work_idx`。原始事件可显式提供 `phase`、`microbatch`，也可用 `mark(on="device", layer="block.7", phase="forward", microbatch=0)` 标记能唯一绑定的设备活动。缺项或冲突见 `missing` 和 `conflicting`，不从相邻事件补齐。
- `matching_boundaries` 表示找到一组有图边记录、回放起止吻合的连接，跨 rank 边两端最多各带一条本地边。零成本边可能并列，它不能确定回放器在并列时选了哪条，也不能证明实测等待量或原因。`no_short_witness` 只表示未找到这类短连接。用 `links` 沿事件 ID 细查，传 `--replay` 会校验图标识，返回的仍是图上的静态依赖。
- `replay_*_ns` 是回放模型的时刻或成本。`counterfactual` 表示是否改写过回放成本，指定终点另见 `sinks`。定位一条样本不代表整步覆盖，实测偏差查看 `delta_ms` 和 `replay_error_ms`。

## 查询接口

`overview` 不需要回放即可查询事件、缺口、证据来源和层标记覆盖数。其他视图显式给出 `--limit N` 或 `--all`，以 `--offset N` 翻页。大结果可以重定向到本轮文件。示例均为可选查询，选择范围和排序由 Agent 决定。

`events` 和 `group` 支持 `--phase forward --microbatch 0`，按阶段和微批汇总可用 `--by rank phase microbatch`。这两个字段按文本匹配，`"0"` 区别于未解析的 `null`。只读事件自身、evidence 及其 pipeline 的标签，冲突时查 `events` 返回的 `rows[].conflicting` 和原始 `detail`。

```bash
q="$s/profile/profile_query.py"
python3 "$q" graph group --replay observed --path --by rank category op --sort sum_ns --desc --limit 8 --workers 2
python3 "$q" graph events --replay observed --path --sort position --desc --limit 3
python3 "$q" graph events --rank 0 --stream 7 --name gather --limit 5
python3 "$q" graph events --layer block.7 --category kernel --limit 10
python3 "$q" graph events --comm-group data --seq 23 --op all_reduce --all
python3 "$q" graph events --replay observed --max-slack-ns 0 --replay-start-ns 0 --replay-end-ns 1000000 --limit 5
python3 "$q" graph links --event "$event_id" --direction up --depth 2 --limit 12
python3 "$q" graph links --event "$event_id" --direction down --kind collective --limit 6
python3 "$q" graph gaps --reason incomplete_wait_record --limit 3
./replay graph variant --zero "$idx"
```

- `events` 返回 ID、全图索引、名称、设备、流、层号、通信字段、原始时间和证据。传 `--replay` 后可查回放起止、余量和成本。`--path --sort position` 按因果路径顺序查看。`--active` 仅保留纳入图计算的事件。未关联的主机包装区间仍可查原始耗时。
- `group --by` 可按 rank、scope、设备、流、名称、类别、层、通信组、操作或序号组合聚合。先全局合并再排序和分页。`sum_ns`、`min_ns` 和 `max_ns` 默认来自观测耗时，指定回放后来自该次成本。跨流或跨卡累加可能重复覆盖同一时间区间，不能解释成步时。
- 两个视图都支持 `--rank`、`--scope`、`--device`、`--stream`、`--category`、`--layer`、`--comm-group`、`--seq`、`--op`、`--event`、`--idx`。同一参数重复表示并集，不同字段取交集。`--name` 按大小写敏感的字面子串筛选。`--start-ns`、`--end-ns` 与设备原始时钟区间求交，跨机应使用回放时间或各自标记。`--workers` 可并发扫描分片。
- `links` 按事件 ID 沿直接上游、下游或双向遍历，可选深度与边类型，返回同流、发射、跨卡及张量关系的边界和来源。按返回的 `src` 或 `dst` 再查事件细节。`gaps` 可按事件、原因或 Rank 查证据缺口，指定 Rank 时仅查对应分片，共享报告的组级缺口请不带 Rank 查询。
- `overview.labeled_layers` 是带层标记的事件数，零表示当前输入无法定位层。空结果不等于不存在该工作。证据不足时保留未知，按任务需要自行决定补采或改查其他维度。
