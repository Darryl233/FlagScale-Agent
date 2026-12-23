# 独立工具用法

以下路径变量 `s` 指向当前 Skill 的 `scripts` 目录。每个文件可以单独拷贝。命令行脚本用 `python3 "$s/类别/文件名.py" --help` 查看参数。示例中的变量由调用者设置。Python 函数示例需把相应文件放在 Python 导入路径中。

## 查看设备和容器

```bash
python3 "$s/resources/probe_devices.py" --nvidia --rdma
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$host" python3 - --nvidia --rdma < "$s/resources/probe_devices.py"
python3 "$s/resources/probe_devices.py" --container "$container"
```

按选项调用本机工具。`devices`、`compute`、`topology`、`container` 各自保留退出码、标准输出、错误输出或启动异常。`container.stdout` 是 Docker 返回的 JSON，包含容器 ID、镜像 ID、运行状态、特权标记和挂载。`rdma` 是各端口状态文件的读数。缺失工具、空读数或单次采样不能证明空闲、可用带宽或使用权。其他后端可直接用厂商工具和调度器。

## 本机设备互斥

```bash
python3 "$s/resources/device_lease.py" show --directory "$work" --owner "$ticket" "$uuid_a" "$uuid_b"
python3 "$s/resources/device_lease.py" acquire --directory "$work" --owner "$ticket" "$uuid_a" "$uuid_b"
```

`work` 为已存在的本地目录。每笔申请使用唯一 `ticket` 和全部物理设备 ID。`acquire` 在同一 SQLite 事务中完成整组申请，同目录、同编号、同一组可重复申请。冲突时不占用部分设备。`show` 只报告所查 ID 的 `free`、`owned` 或 `busy`。共享库 `~/.flagscale/training-rsi/locks/devices.sqlite` 沿用原有 UUID 锁，不受会话目录影响。作用域为同一提交机和用户，无法替代外部调度或跨主机互斥。锁不会自动过期。确认所有节点都已退出后，使用原参数显式释放。

```bash
python3 "$s/resources/device_lease.py" release --directory "$work" --owner "$ticket" "$uuid_a" "$uuid_b"
```

## 远端执行与回执

可以直接经 SSH 调用调度器、容器命令或远端 Shell。下例在一个已授权的远端工作目录下创建独占目录并记录一次命令的输出。将路径和命令换成对应环境的值。多节点共享存储上为各节点使用不同的目录。长作业优先使用有持久作业 ID 的调度器。

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$host" 'sh -s' <<'REMOTE'
set -eu
umask 077
cd /path/to/authorized/work
mkdir unique-job-and-node
cd unique-job-and-node
printf '%s\n' "$$" > shell.pid
rc=0
/path/to/command > stdout.log 2> stderr.log || rc=$?
printf '%s\n' "$rc" > exit.tmp
mv exit.tmp exit.code
exit "$rc"
REMOTE
```

查询原作业 ID、对应节点的日志和 `exit.code`。前台 SSH 可能随连接中断。PID 会复用，不能仅凭 PID 判断进程身份。无退出文件时作业状态未知。

## 逐步日志与统计

```bash
python3 "$s/measurement/megatron_steps.py" < train.log > steps.jsonl
python3 "$s/measurement/performance.py" --first "$start" --last "$end" --peak "$device_peak" < steps.jsonl
```

`megatron_steps.py` 从单个日志流提取实际存在的 iteration、consumed、samples、step_ms、tflops_per_gpu、loss、nan 等字段。日志同时提供 skipped 和 nan 计数时才生成 `skipped`。使用逐步日志，区间均值不能还原单步。工具不推断样本身份或有效 token。

`performance.py` 可直接读任意来源的逐步 JSON Lines，按 `iteration` 闭区间计算。时间来自 `step_ms` 之和或显式传入的同窗口墙钟 `--elapsed-ms`。每步提供有效 `tokens` 时输出 `tokens_s`。`--peak` 指单卡对应精度 TFLOP/s，配合窗口内 `tflops_per_gpu` 算术平均计算 `mfu_percent`。该脚本只统计提供的测量，独立核对样本和语义。

## 配对步时统计

每对按实际执行顺序输入两份测量，A 表示对照，B 表示候选，`ms` 为每次独立测量的平均步时。比较前核实设备、窗口、每步有效工作量和数值条件一致。

```bash
python3 "$s/measurement/paired_stats.py" <<'JSON'
[
  [{"id":"a1","arm":"A","ms":12},{"id":"b1","arm":"B","ms":7}],
  [{"id":"b2","arm":"B","ms":9},{"id":"a2","arm":"A","ms":8}]
]
JSON
```

输出逐对 A 减 B 的步时差、各自均值与极差。步时降幅使用 A 的均值作分母，等工作量吞吐增幅使用 B 的均值作分母。工具不指定对数、顺序或收益阈值。

## 使用 measurement/batch_identity.py 采集样本和掩码

```python
from batch_identity import sample_rows, merge_batches

rows = sample_rows(cpu_batch, seq_length)
# replicas 为同一次更新收集的 (数据并行 rank, 此 rank 按微批顺序拼接的 rows) 列表
identity = merge_batches(replicas, dp=dp, micro_batch=mb, micro_batches=count)
```

`sample_rows` 需要 NumPy 和尚未分片的 CPU 张量。输入键为 `tokens`、`labels`、`loss_mask`、`position_ids`，形状均为 [batch, sequence]，掩码为二值。逐行计算内容与掩码摘要。`merge_batches` 只适用于按微批、DP rank、本地行连续分配的管线，校验副本一致性并去重。其他形状、加权掩码或数据分发规则应按真实语义独立观测。输入侧摘要无法证明后续变换和最终掩码正确。

## 对照两次更新轨迹

把同一步的实测字段写在同一行。示例只展示数据格式，所用字段由调用者指定。

```json
{"iteration":1,"skipped":false,"loss":1.23,"samples":8,"tokens":400,"sample_id":"...","mask_id":"..."}
```

```bash
python3 "$s/measurement/compare_updates.py" reference.jsonl other.jsonl \
  --first "$first" --last "$last" --metric loss --atol "$atol" --rtol "$rtol" \
  --equal samples tokens sample_id mask_id
```

两份文件均应恰好覆盖含预热的指定范围。按步检查连续性、未跳步、`--equal` 列出的字段完全一致、指标有限及绝对误差不超过 `atol + rtol × |reference|`。可换指标或增加任意身份字段。返回 0 表示所查字段一致且误差在容差内，1 表示存在差异，2 表示输入缺失或无效。输出每步差异和最大绝对误差。

## 局部微基准

将 `measurement/microbench.py` 放入导入路径。传入同一输入条件下的两个可调用对象。

```python
from microbench import probe

stats = probe(original, candidate, inputs, compare, synchronize,
              signature=shape, warmup=warmup, repeats=repeats)
```

`inputs()` 返回 `(args, kwargs)`，每次交替顺序，复制输入并调用 `synchronize()`。`compare(a,b)` 在不等价时抛错或返回假。可传入 `clone` 及提供 `reset()`、`peak_bytes()` 的 `workspace`。输出中位数和原始样本，不外推整步收益。
