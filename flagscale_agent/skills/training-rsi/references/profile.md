# 轨迹、回放与预测误差

`s` 指向 Skill 的 `scripts`。各文件可单独复制调用，命令行示例使用调用者提供的路径。时间线和显存模型仅反映输入覆盖的工作。

## 采集与转换

将 `profile/cuda_observe.py` 放在导入路径上，使用调用方已有的 PyTorch CUDA 上下文。调用 `capture_step` 对指定的一次调用采样，写入新的 Chrome Trace 文件。仅需要按名称累计的 CUDA 耗时与调用次数时，可改用 `output, events = observer.profile_step(step, *args, **kwargs)`。两种调用各执行一次目标函数，都会引入同步开销。

```python
from cuda_observe import DeviceObserver

observer = DeviceObserver(torch)
device = observer.identity()
output = observer.capture_step("step.json", step, *args, **kwargs)
memory = observer.peaks()
```

`peaks()` 反映当前设备自上一次重置以来的分配与保留峰值。`profile/trace_events.py` 也可以直接读取外部导出的轨迹。

```bash
python3 "$s/profile/trace_events.py" step.json --format chrome --scope capture-A-r0 \
  --rank 0 --step 7 --category kernel --serial-streams > events.json
python3 "$s/profile/trace_events.py" kernel_details.csv --format kernel-csv \
  --scope capture-B-r1 --rank 1 > other.json
python3 "$s/profile/trace_summary.py" < events.json
```

- `--scope` 是每份采集文件的唯一标签。事件 ID 含标签及原始数组下标或 CSV 行号。输入时间单位为微秒，输出保留纳秒时间戳、耗时和毫秒成本。保留可用的设备、流、步、rank 与相关标识。已标注的 rank 须与指定 rank 一致。
- Chrome 格式读取完整时段事件 `ph=X`。`--category` 可重复指定，按实际分类筛选，避免把嵌套 CPU 区间和设备事件重复计费。CSV 解析 `Start Time(us)` 和 `Duration(us)`。无步号时标注 `unassigned`，仅对已确定的单步文件传入 `--step`。
- `--serial-streams` 在同一份采样、同一进程和设备内按起始时间连接同一已知串行流的相邻事件。流信息缺失则不连边，重叠则报错。跨流等待、张量读写和跨 rank 通信需要调度或同步证据。仅凭时间先后、事件名或 correlation 不建立这些依赖。
- `profile/trace_summary.py` 按采集、rank、设备和步号分组，分别报告事件耗时之和、区间并集、首尾跨度、空隙及按名称汇总的调用次数和耗时。空隙只表示当前输入未覆盖的时间。

构建完整事件图时保留主机和同步事件。参考[依赖提取与校验](dependencies.md)使用同一次运行的多个来源。上面的单类热点示例没有保留完整证据。

## 比较依赖图

大规模轨迹可用[并行构图、二进制回放和分片索引查询](parallel-profile.md)。该说明也包含从原始时间线选择单步、保留层标记和显式处理同流重叠的方法。

```bash
python3 "$s/prediction/critical_path.py" < events.json
python3 "$s/prediction/critical_path.py" --candidate changed.json --measured-ms 15 < parent.json
python3 "$s/prediction/critical_path.py" --scenarios times.json --measured-ms 15 < parent.json
```

times.json 可写成 `{"a_only":{"a":2},"b_only":{"b":1},"joint":{"a":2,"b":1}}`。用图里的事件编号作为键，值为替换后的耗时，单位毫秒。每组从同一父图独立计算，保留原有依赖，返回模型步时、路径、变化事件的松弛量和相对父图的节省量。数值只描述给定假设。

输入可以是事件数组，也可用以下格式附加已核实的依赖。`edges` 中每对 ID 按前驱、后继排列。多个来源可合并为同一事件数组，确保 ID 唯一并核对其属于同一次运行与测量窗口。

```json
{"events":[{"id":"a","ms":4},{"id":"b","ms":3,"after":["a"]},{"id":"c","ms":5}],"edges":[["c","b"]]}
```

同名 `resources` 按输入顺序串行。`--candidate` 接受完整的另一张图，允许修改事件、成本和依赖，也可改用 `--zero a` 把指定事件耗时置零并保留依赖。输出一条最长路径、每个完成时间和总时长。比较时 `savings_ms` 是父图减候选图的耗时差。`--measured-ms` 指同条件下父方案的真实步时，`replay_error_ms` 为回放与实测的绝对差。

回放只按已知前驱计算最早开始时间，不强制重现原始时间戳及其中的空隙。排队、迟发、资源争用和额外传输需显式建模。缺失依赖时局部轨迹无法代表整步。

## 显存生命周期

```bash
printf '%s\n' '[{"rank":0,"storage_id":"x","start":0,"end":2,"bytes":1024}]' | python3 "$s/prediction/live_memory.py"
python3 "$s/prediction/live_memory.py" --candidate new.json --capacity capacity.json < old.json
```

两侧提供完整的分配数组，时间使用相同单位，存活区间左闭右开。别名共用逐卡底层存储标识和完整分配大小。容量是按 rank 编号索引的字节数对象，例如 `{"0":4096}`。按卡分别重算全程峰值，`delta_bytes` 为新峰值减旧峰值，`headroom_bytes` 为容量减新峰值。不会假定未观测分配为已知，输入不完整时不能据此确认实际余量。

对连续、无填充的张量，可用本地 `shape` 和每元素字节数 `itemsize` 代替 `bytes`。例如同卡同时驻留的多层等形权重可将本地层数作为一个维度。存在填充、视图或池化时以底层实际 `bytes` 为准。`--breakdown` 展开各卡首次达到峰值时的存储明细，同一存储只出现一次。分别报告按形状估算和运行时实测的结果。

```bash
python3 "$s/prediction/live_memory.py" --breakdown <<'JSON'
[
  {"rank":0,"storage_id":"weights","start":0,"end":5,"shape":[4,8,16],"itemsize":2},
  {"rank":0,"storage_id":"workspace","start":2,"end":3,"bytes":256}
]
JSON
```

## 预测与实测

```bash
python3 "$s/prediction/residuals.py" predicted.json observed.json
```

两个文件各含同单位的数值对象，例如 `{"step_ms":12.3,"peak_bytes":{"0":8000},"local_ms":{"op1":2}}`。只传需要比较的数字，按键及 rank 对齐。`residual` 为实测减预测，另列绝对误差与仅一侧提供的字段。工具不依据误差更新队列或调整预测。


### 预测区间的核对

residuals.py 对每个可比量分别计算。点预测的 residual 为实测减预测。区间预测用同单位的对象表示，如 `{"lower":75,"upper":86}`。返回的 residual_interval 是实测依次减去上界和下界，within_interval 表示是否落在闭区间内，distance 是到区间的最小绝对距离。缺失项单列，保留每个 rank 的原始数据和测量口径。
