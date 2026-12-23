# 大规模 Profile 构图、回放和按需查询

三个工具各自独立。`profile/parallel_graph.py` 生成分片索引和二进制依赖图，`prediction/parallel_replay.cpp` 计算全局最长路径，`profile/profile_query.py` 只读查询。可在有数据的机器保留图，只将选中的结果传回控制机。命令示例的 `s` 指向本 Skill 的 `scripts`。输入、输出目录、并发数、保留的证据和查询条件由调用方选择。

## 从采集到分片

使用[依赖提取说明](dependencies.md)中的同一次启动、同一步、不同 scope 的事件文件。每个文件可独立转换、提取发射、等待和张量关系，各 Rank 之间可以用环境的进程池并发。构图也接受单个分片。不需要把所有 Rank 的事件合成一个 JSON。

- `trace_events.py --window-label LABEL` 要求恰好一个同名 Chrome `user_annotation`。只取起始时刻位于该半开区间的其他事件，保留原始数组下标。不会截断跨界事件，须核对采样覆盖。
- `--serial-streams` 默认拒绝同流重叠。在有证据支持串行语义时，可同时传 `--clip-overlaps audit.json`，把前一事件结束点截到后一事件起点。新日志记录两端 ID、原始起止和重叠量。完全包含、起点相同或已有日志时拒绝处理。保留原件，报告处理量。
- 层号可来自原始 `layer`、`layer_id`、`Layer`、`Layer ID`，或显式 `--annotations` 中的 `{"scope:123":{"layer":"block.7"}}`。也可用 `mark(on="device", layer="block.7")` 关联唯一设备活动。缺少观测时不根据名称、序号或出现次数猜层号。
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

## 查询接口

`overview` 不需要回放即可查询事件、缺口、证据来源和层标记覆盖数。其他视图显式给出 `--limit N` 或 `--all`，以 `--offset N` 翻页。大结果可以重定向到本轮文件。示例均为可选查询，选择范围和排序由 Agent 决定。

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
