# 从分布式采样构建关键路径

每个脚本独立运行。`s` 指向 Skill 的 `scripts` 目录。先选择同一次启动、同一个训练步的各 rank 文件。以下命令在本轮新的分析目录中运行，以两份采集为例。缺失的证据可在输出中单独查看。

## 一次采集同时获得时间线与张量信息

把 `profile/trace_markers.py` 放入目标进程的 Python 导入路径。若部署的 PyTorch 提供 `ExecutionTraceObserver`，可用以下上下文同时采集 Chrome 时间线和执行记录。每个 rank 用不同的新目录。仅对授权的采样运行插桩，勿在已开启的 profiler 内重复启用。

```python
from trace_markers import capture

activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
with capture(f"rank-{rank}", activities=activities, cuda_sync=True):
    train_step()
    torch.cuda.synchronize()
```

输出 `trace.json` 和 `execution.json`。采集范围需覆盖相关生产者与消费者。使用支持该选项的 PyTorch 时，`cuda_sync=True` 请求额外的 CUDA 同步事件。若接口不支持，工具会明确报错，可以改用带实际同步标记的轨迹。CPU 单机测试只传 CPU 活动，省略 `cuda_sync` 参数和设备同步。只有 Chrome 文件时仍可用其余证据。原始轨迹、执行记录与标记可能含输入信息和代码路径，应留在授权目录。

## 从原始文件到回放

若每个 rank 有大量事件，可分开生成本地依赖，使用[并行构图与按需查询](parallel-profile.md)合并。以下展示单进程 JSON 图的用法。

```bash
p="$s/profile"
for rank in 0 1; do
  python3 "$p/trace_events.py" "rank-$rank/trace.json" --format chrome \
    --scope "r$rank" --rank "$rank" --run trial-A --step 7 --serial-streams \
    > "r$rank.json" || exit 1
done
python3 "$p/launch_dependencies.py" r0.json r1.json > launch.json
python3 "$p/stream_dependencies.py" r0.json r1.json > stream.json
python3 "$p/collective_dependencies.py" r0.json r1.json > collective.json
python3 "$p/pipeline_dependencies.py" r0.json r1.json > pipeline.json
python3 "$p/tensor_dependencies.py" r0.json r1.json \
  --execution r0 rank-0/execution.json --execution r1 rank-1/execution.json > tensor.json

python3 "$p/dependency_graph.py" r0.json r1.json --ranks 0 1 \
  --report launch.json --report stream.json --report collective.json \
  --report pipeline.json --report tensor.json --serial-launches > graph.json
python3 "$s/prediction/critical_path.py" < graph.json
```

- 用实际的运行标识、步号与 rank 替换示例。`--scope` 每个来源唯一。多步原始轨迹先按已知真实边界提取目标步。`--step` 只用于已知的单步文件，不能把不同步强行合并。保留 runtime、CPU 和同步记录，只筛 kernel 会丢失发射与张量映射。
- 加入更多 rank 时，把同一组归一化文件传给各个提取器和构图工具。每份报告都包含输入文件摘要。文件变动后重新提取，不混用其他采样。昇腾的 `kernel-csv` 可提供同流时序和显式标记，单份算子 CSV 通常缺少发射与通信语义。
- 按需使用各提取器，`--report` 可重复。没有执行文件时省略 `--execution`，张量工具仍可分析显式版本。`--serial-launches` 额外连接同一主机线程中明确不重叠的发射调用，不填充 CPU 空隙。
- 默认以所有保留事件完成为终点。确定本步必需的最终更新时，给 `dependency_graph.py` 重复传入 `--sink r0:123` 等实际终点，保留这些终点及其上游。先核对所有 rank 的终点，避免只看到快卡。

## 证据与匹配规则

| 关系 | 从哪里获得 | 不能确认时 |
|---|---|---|
| 发射 | 同一采集、rank、步中唯一的 runtime 或 driver `correlation` 关联设备活动。发射开始是设备开始的前提，允许 API 返回与设备重叠。 | `External id` 仅用于上层算子绑定。相关号缺失、重复或时间矛盾时列出缺口。 |
| 跨流 | Kineto `cuda_sync` 的 `wait_on_stream`、`wait_on_cuda_event_record_corr_id`、对应 EventRecord API、源流各次提交和目标流后继。 | 只有等待调用名或 GPU 时间接近无法确定生产者。可补充带代次的记录与等待标记。 |
| 集合通信 | 读取 `Collective name`、`Process Group Name`、`Process Group Ranks` 和 `Seq`，映射到唯一设备活动。按运行、步、组和序号匹配，核对完整全局成员与操作。 | 缺 rank、重复参与、成员或操作矛盾时跳过该组推导。稀疏交换按 `Out split size` 中非零的接收来源或显式 `sources` 建边。 |
| 流水线 | 两端共享的组、全局源与目标、微批、方向、消息编号，附加大小、类型或形状可供核对。 | 两端本地序号各自增长。缺少共享标识时保留未配对证据，不能用时间最近的消息替代。 |
| 张量 | 用 `Record function id` 对齐 `execution.json` 的 `rf_id` 和算子名，按存储、区间和原地写入声明提取读后写、写后读、写后写。设备侧需能由外部编号定位唯一 kernel。 | 嵌套调用只取匹配的外层。窗口外输入、部分别名、无法唯一绑定设备实现、并发访问歧义会产生缺口。复杂视图和混合设备路径宜显式标记。 |

## 补充原轨迹没有的标识

可以在归一化命令加入 `--annotations observed.json`。键是 `scope:原始事件下标`，取自初次归一化结果。以下仅展示字段形状，每条标记都应来自框架、采样或已确认的同步语义。不要手填猜测的依赖。

```json
{
  "r0:15": {"record":"ready@7","writes":["activation@1"]},
  "r0:24": {"wait":"ready@7","reads":["activation@1"]},
  "r0:30": {"overwrites":["activation@1"],"writes":["activation@2"]},
  "r0:38": {"collective":{"group":"ep","seq":"12","members":[0,1],"op":"all_to_all","sources":[1]}},
  "r0:40": {"pipeline":{"side":"send","src":0,"dst":1,"group":"pp","direction":"fwd","microbatch":3,"message":"hidden","bytes":4096}}
}
```

- 对应接收端使用 `side=recv`，其余消息身份与发送端一致。标记实际传输活动，异步 API 的返回不能代替接收完成。对每个接收 rank 分别提供实际贡献的全局来源。组内排序与分片表的顺序必须一致。
- `record` 标注信号发出前最后完成的工作，`wait` 标注等待后的首个消费者。标识包含复用代次。`overwrites` 声明要覆盖的旧版本，与旧版本的生产者及读者建立依赖。输入输出版本作用域限于本次采集和 rank。
- 也可用 `with mark(on="device", writes=["activation@1"]): ...` 包裹有且仅有一次对应设备活动的代码，`mark` 从 `trace_markers.py` 导入。工具先用外部编号关联，再检查标记范围内同线程发射的唯一设备活动。`on="host"` 仅用于同步的 CPU 工作。标记只传递证据，不插入实际同步。

## 如何读回结果

`graph.json` 中 `analysis.links` 保留证据和边界类型。`@start/` 和 `@finish/` 是零耗时边界。以对端已经开始作为本端收到贡献的必要条件，不能把对端整段通信耗时再加到本端。对端开始到本地完成的约束只能给出下界。不同采集文件之间不直接比较设备时钟。

核对 `analysis.gaps`、`coverage`、`evidence_counts`、遗漏的 CPU 范围和终点覆盖。循环、未知引用、跨步拼接或输入摘要不符会报错。没有发现缺口也不证明全部依赖已采集。

回放输出 `path` 为一条最长路径，`path_events` 标注该路径各事件的 rank、名称、耗时和回放完成时间。`slack_ms` 是在当前依赖模型下各节点可容许的延迟。多条路径可能同时没有余量。用 `--measured-ms` 核对同口径无采样步时，再以 `--zero` 或 `--candidate` 计算反事实。若多种解释都符合现有数据，保留不确定性。原始等待、发射间隔、带宽争用及新实现的开销不能从依赖关系自动还原。
