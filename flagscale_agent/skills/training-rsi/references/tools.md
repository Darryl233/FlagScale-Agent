# 独立工具用法

以下路径变量 `s` 指向当前 Skill 的 `scripts` 目录。每个文件可以单独拷贝。命令行脚本用 `python3 "$s/类别/文件名.py" --help` 查看参数。示例中的变量由调用者设置。Python 函数示例需把相应文件放在 Python 导入路径中。

## 进程组核验

使用 PyTorch 默认进程组时，可在有用卡授权的独立诊断中用 `research(action="stage", modules=["group_probe"], directory="search")` 暂存探针。沿用实际启动器、设备分配和通信环境。每个进程的 LOCAL_RANK 对应其可见设备中的序号时，入口参数可写成

```bash
"$staged/group_probe.py" --attempt "$attempt" --backend "$backend" --device-type "$device_type"
```

attempt 必须和提交编号一致。若各进程单独屏蔽设备、后端不提供 UUID，或合入训练前的互联检查，在所有参与者选定设备并初始化默认进程组后调用 `group_probe.check(attempt, device, local_rank, device_id)`，传入实际张量设备和核实过的租约标识。观察结果由 rank 0 写到标准输出，须直接回传。使用命令行的 CPU 诊断以 hostname:cpu:local_rank 表示逻辑槽位。

用 `experiment(action="diagnose", id=...)` 核对 collective_observation、device_observations 和各端真实终态。工具检查每个 rank 的输入与求和结果、一次源端随机整数广播的收发值、作业编号、参与者、设备集合与回执主机。reported_consistent 只表示这份自报与登记信息相符。not_observed 和 unverified 不证明通信失败。默认检查不测带宽。

若有效带宽会影响取舍，可在同一独立诊断的所有进程追加 `--collective all_to_all --payload-bytes 16777216 --dtype bfloat16 --warmup 3 --repeats 10`。参数仅作示例，按实际负载、设备内存和后端支持选择。支持 all_reduce、all_gather、reduce_scatter、all_to_all，类型为 float32、float16 或 bfloat16。payload_bytes 指每个 rank 的完整张量大小，聚合取输出、分散取输入，等分时须能整除组大小和元素字节数。预留输入、输出和后端工作区。用 Python 时传同名下划线参数组成的 benchmark 字典。计时使用零张量，单独的求和与广播负责连通性检查。

collective_observation.benchmark 报告全组最慢 rank 整批墙钟除以次数，包含发射和末端设备同步，排除预热和起始屏障。payload_GBps 为完整张量字节数除以该时间，十进制 GB/s。normalized_GBps 乘以 (组大小−1)/组大小，all_reduce 再乘 2。二者均不能直接解释为某块网卡或某段跨机链路的带宽。仅在通信组、流量口径、算子、负载和重叠条件可比时用作模型假设，报告作业来源。

## 多进程 DataLoader 与临时目录

共享存储上多个进程争用 Triton / Inductor 缓存时，可用 `research(action="stage", modules=["rank_env","loader_ipc"], directory="search")`。将两个脚本部署到授权目录。把 rank_env 放在各 rank 的 Python 入口前，传已存在、无符号链接的本轮绝对目录。先在相同路径和解释器下检查套接字。下例的训练命令表示每个 rank 内执行的部分。

~~~sh
"$python" "$staged/rank_env.py" --root "$run" -- "$staged/loader_ipc.py" --root "$run" --workers "$workers" --timeout "$seconds"
"$python" "$staged/rank_env.py" --root "$run" -- -m "$module" "$@"
~~~

每次创建独立的短目录作为 TMPDIR，在其下分设 TRITON_CACHE_DIR、TORCHINDUCTOR_CACHE_DIR 和 XDG_CACHE_HOME。完成后目录保留。根目录过长仍可能使套接字绑定失败。入口用同一解释器重新执行，保留工作目录和进程组。调用时需在 `--` 后显式保留所需的 Python 选项。每次都会冷编译的部分要在对照组保持一致，另计启动开销。自定义入口若覆盖环境变量，需重新核验。

多进程加载前，可用 `research(action="stage", modules=["loader_ipc"], directory="search")` 暂存探针。由有权提交的角色部署到本轮目录。在真实工作目录、临时目录、环境变量和相同 Python 启动设置下单独执行，保留退出码与 JSON。调整每个 rank 的编译缓存或 TMPDIR 后，在新路径复核，原目录通过不能证明新路径能绑定 AF_UNIX 套接字。TMPDIR 须已创建且位于授权目录中，--root 指向本轮专属的绝对路径。每个 rank 的路径长度、权限和启动方式可能不同。

~~~sh
"$python" "$staged/loader_ipc.py" --root "$run" --workers "$workers" --timeout "$seconds"
~~~

用 --start-method 指明训练使用的多进程启动方式，否则取当前 Python 的默认值。--workers 取实际加载进程数，正数会经 DataLoader 真实传输 CPU 张量，零只测套接字。核实 effective_directory、listener_path_bytes、listener_bound 与 tensor_transfer。Python 会把相对 TMPDIR 展开为绝对路径，并为资源共享创建下级目录。仅检查变量字符数或手造一个短套接字会漏掉问题。若不在探针中复现训练的自定义初始化，必须单独核对差异。

## 核对实际使用的 Python 实现

`measurement/implementation_identity.py` 可单文件放到本轮接入目录。重建、切换补丁或调整模块路径后，核对最终运行的版本。

```python
from implementation_identity import inspect_source, manifest, observe

# 静态观察，找出同一作用域内的重复定义及可能的调用行，不导入目标文件
source = inspect_source(path, ["step", "hook"])
# 检查当前绑定的函数，expected_sha256 来自已核实的版本
binding = observe(path, function=loaded_function, expected_sha256=expected_sha256)
# 每个端点在实际绑定后收集实现及生效配置。用稳定名称对齐不同目录。
identity = manifest(
    {"entry": entry_path, "override": loaded_module.__file__, "observer": observer_path},
    {"chunk": effective_chunk, "mode": active_mode},
)
# 若需要证实实际进入，在被观察函数内部的诊断分支直接调用一次
entry = observe(__file__)
```

manifest 返回路径、逐文件 SHA256、生效参数和组合 digest。files_digest 只汇总文件逻辑名和内容摘要，settings_digest 只汇总传入的参数。把清单写入本轮目录供复核，用 digest 上报 implementation。逻辑名和内容参与组合摘要，目录前缀不参与。所有影响执行的配置取运行时值。纯标识用途的作业名、端口和日志路径单独记在运行记录，不进入实现摘要。不要记录凭据。工具仅覆盖明确传入的组件。修改独立模块、动态补丁或其他运行分支时，把它们纳入清单，在实际调用点单独核对是否生效。

以授权的源文件绝对路径为准。重复定义可能是条件分支，静态调用可能不可达，别名或动态分发也可能在静态结果中缺席。binding 表示当前传入的函数，entry 记录直接调用 observe 的代码位置。两者均不能证明另一个分支、另一进程或所有 rank 已执行。以 rank、步号和实现摘要关联各端实测。

用 `-m` 或 `runpy` 运行时，同一个文件可能同时存在于包模块和独立的 `__main__` 中。若在迭代函数中已取得本次真正传入的 Python 前向回调，可以在一次同步调用期间包装它查找的全局函数。无需提前导入入口。适配代码负责实参、返回值和计数含义。

修改采集包装器后，在提交前可用 `measure(action="implementation", input="search/wrapper.py")` 静态检查。`direct_callbacks` 列出直接赋给属性或映射项、且函数体调用首个形参的顶层函数。核对赋值行、调用行和真实调用方式。若函数签名是 `around(original, *args, **kwargs)`，直接赋值不会替你传入 original。正常的回调也可能匹配。别名、动态注册、嵌套定义和装饰器等情况需要另查。没有匹配也应核实包装器实际收到的参数与命中次数。

```python
from implementation_identity import hook_globals

def around_batch(original, *args, **kwargs):
    batch = original(*args, **kwargs)
    capture_batch(batch)  # 由调用者按真实接口实现
    return batch

with hook_globals(actual_forward, {"get_batch": around_batch}) as hits:
    result = original_step(*step_args, **step_kwargs)
```

仅用于本进程独占该命名空间的同步区间。退出时还原，异常也会还原，若第三方改写则保留第三方改动。hits 按名称统计进入包装器的次数。提前绑定的引用、局部变量、闭包和属性访问可能绕开包装器。逐项核实输入、损失现场与每次更新，不能用调用次数代替数值验证。

`same_path` 核对代码对象声明的路径。`code_matches_source` 比较同一解释器重新编译得到的代码对象，不执行源文件，路径不一致时不作比较。它无法验证闭包值、全局变量、默认参数、动态生成代码或底层扩展。一次读取与编译可能影响计时，在独立诊断或计时区间外使用。版本变更时把结果写回同一共享证据的新版本，核对依赖旧证据的结论。

## 查看设备和容器

```bash
python3 "$s/resources/probe_devices.py" --nvidia --rdma
[[ $container =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] &&
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$host" python3 -B - --nvidia --rdma --container "$container" < "$s/resources/probe_devices.py"
python3 "$s/resources/probe_devices.py" --container "$container"
```

按选项调用本机工具。可加 --extended 采集驱动、温度与性能状态，--nvlink 查询链路状态，--inside 同步在指定容器内取证。多次采样传 --samples 和 --interval 秒，返回带时间戳的 samples 数组。示例的容器名取自任务授权清单，仅使用字母、数字、点、下划线和连字符，首字符为字母或数字。没有容器时省略 `--container` 及其参数。`devices`、`compute`、`topology`、`container` 各自保留退出码、标准输出、错误输出或启动异常。`compute` 只查询设备 UUID、PID 和占用显存。`rdma` 是各端口状态文件的读数。缺失工具、空读数或单次采样不能证明空闲、可用带宽或使用权。其他后端可直接用厂商工具和调度器。

`container.stdout` 是对指定容器执行 `docker container inspect --format` 返回的 JSON，包含容器 ID、镜像 ID、运行状态、特权标记、挂载、网络模式、IPC 模式、共享内存字节数和资源限制。以 `ulimits` 的 `Name` 匹配对应项目，未配置的项目需在容器内核对实际值。需要补查字段时直接在查询端选取，避免完整导出后再过滤。工具不列举其他容器，不获取环境变量或命令行。

指定 `--container 名称 --inside` 时，`inside.shm_stat` 记录容器内 `/dev/shm` 的文件系统计数，不枚举文件。摘要和多次采样的 `inside.shm` 给出总字节、当前可用字节及 inode 总数和余量。查询失败时为 null，旧原件可无此字段。`container.shm_size_bytes` 只反映配置容量。采样无法确定占用归属或预留后续作业所需的空间。

### 离线查看探测结果

将 `resources/probe_devices.py` 的 JSON 原件传给 `resources/probe_view.py`，按采样时间对照执行端与容器内的设备、进程和错误。使用原生工具时可直接用 experiment 的 inspect 查看同一版本。

```bash
python3 "$s/resources/probe_view.py" < "$work/probe.json"
```

每行保留不同采集视角。processes 为空数组表示该查询只返回表头，null 表示结果缺失或不可读。设备差集只在两侧均有有效标识时计算。进程列表、显存使用、外部预留和本地设备锁分别核验。

## 本机设备互斥

```bash
python3 "$s/resources/device_lease.py" show --directory "$work" --owner "$ticket" "$uuid_a" "$uuid_b"
python3 "$s/resources/device_lease.py" acquire --directory "$work" --owner "$ticket" "$uuid_a" "$uuid_b"
```

`work` 为已存在的本地目录。每笔申请使用唯一 `ticket` 和全部物理设备 ID。`acquire` 在同一 SQLite 事务中完成整组申请，同目录、同编号、同一组可重复申请。冲突时不占用部分设备。`show` 只报告所查 ID 的 `free`、`owned` 或 `busy`。共享库 `~/.flagscale/training-rsi/locks/devices.sqlite` 沿用原有 UUID 锁，不受会话目录影响。作用域为同一提交机和用户，无法替代外部调度或跨主机互斥。锁不会自动过期。确认所有节点都已退出后，使用原参数显式释放。

```bash
python3 "$s/resources/device_lease.py" release --directory "$work" --owner "$ticket" "$uuid_a" "$uuid_b"
```

## 核对入口实收参数

`resources/argv_probe.py` 是可选的替代入口。预期文件是原始参数的 JSON 字符串数组，按入口实际约定准备，不从待测脚本反推。每个调用者使用独立的新回执路径。

```bash
work=$(mktemp -d "$PWD/probe.XXXXXXXX") || exit 1
printf '%s\n' '["--label","a b","","--label","*"]' > "$work/expected.json"
rc=0
python3 "$s/resources/argv_probe.py" --exit-code 17 "$work/expected.json" "$work/result.json" -- --label 'a b' '' --label '*' || rc=$?
cat "$work/result.json"
printf 'observed exit %s\n' "$rc"
```

首个 `--` 后的参数原样比较。回执包含数量、摘要、`match`、首处差异下标（从 0 起）、主机、工作目录、解释器和请求的退出码，不记录参数原文。正常写出回执后按指定值退出，默认 0。比较结果和启动器最终报告的退出状态需分别查看。未收到新回执时核实执行位置和提前失败的阶段。探针不启动训练，也不检验训练入口的解析、代码加载或更新。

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

经登录 Shell 再进入容器时，可用标准输入传递脚本，或用 `shlex.join` 为每层 POSIX Shell 编码参数。把脚本用 `json.dumps` 拼到 `sh -c` 后面会让外层提前展开 `$变量` 和 `$(命令)`。用本轮临时目录构造已知退出码和缺失回执两种情况，检查同一条远程查询能否区分，并核对实际读取路径。独占目录创建失败时立即返回，不能只凭已有目录可写就认定属于本轮。

需要记录直接子进程时，可把 `resources/command_receipt.py` 单文件放到运行端。在已授权、已核实的父目录下，为每次启动和每个节点传入不同的新目录及标识。命令按参数数组原样传递，继承调用者的工作目录和环境。下例只做本地演练。

```bash
# 先进入本轮已核实的可写目录
work=$(mktemp -d "$PWD/receipt.XXXXXXXX") || exit 1
python3 "$s/resources/command_receipt.py" "$work/node" "example-node" -- python3 -u -c 'print("ready")'
cat "$work/node/"{request.json,process.json,output.log,exit.json}
```

目录已存在时不执行命令。`request.json` 记录主机、标识、包装进程和参数摘要，环境与源码需另行核对。`process.json` 记录直接子进程 PID，在 Linux 上尽量记录启动 ticks、系统启动 ID 和 PID 命名空间。身份字段不完整或发生变化时不能据此操作进程。`output.log` 合并标准输出与错误。创建子进程失败会记录 `error.json`。正常等到子进程退出后写入 `exit.json`，负返回码表示信号。缺失退出回执时核查原作业。子进程退出不证明所有后代或其他节点已结束。工具不分配资源、不重试、不停止进程。

在原节点和原 PID 命名空间内可再次读取直接子进程的身份。下例仅打印回执与当前观测，不发送信号。

```bash
PYTHONPATH="$s/resources" python3 - "$work/node" <<'PY'
import json, sys
from pathlib import Path
from command_receipt import process_identity
saved = json.loads((Path(sys.argv[1]) / "process.json").read_text())
print(json.dumps({"saved": saved, "observed": process_identity(saved["pid"])}))
PY
```

进程退出或无法读取时可能返回 `identity_error`，不能由此推断其退出码。PID 相同仍需比较启动标识、命名空间和系统启动 ID，并核实作业运行路径与剩余子进程。

把提交时的作业编号、节点与命令摘要，和实际采集的回执、日志路径及文件摘要逐项对应。先对每个运行分别验证身份，再比较指标。两个不同作业可以产生完全相同的逐步日志。单凭文件哈希或解析器回填的运行名无法证明来源。A、B 作业编号通常不同，各自与自己的提交记录核对，避免把编号放进跨方案的 `--equal`。

## 逐步日志与统计

```bash
python3 "$s/measurement/megatron_steps.py" < train.log > steps.jsonl
python3 "$s/measurement/megatron_timers.py" --window 4 6 --timer forward-backward < train.log
python3 "$s/measurement/performance.py" --first "$start" --last "$end" --peak "$device_peak" < steps.jsonl
```

`megatron_steps.py` 从标准输入提取实际存在的 iteration、consumed、samples、step_ms、tflops_per_gpu、loss、grad_norm、learning_rate、loss_scale 等字段。保留跳步和异常计数 `skips`、`nan`，二者都存在时才生成 `skipped`。使用逐步日志，区间均值不能还原单步。工具不推断样本身份或有效 token。

`megatron_timers.py` 读取与迭代行相邻的 max 或 (min, max) 表，可重复指定 `--timer`。ms 沿用最大值，双值表保留 min_ms 和 max_ms。仅当整个窗口都报告该项最小值时才给出最小值均值。极差不能解释成通信等待时间。与原生 `measure(timers)` 共用解析器。按 `shared_iteration_labels` 核对哪些打印步包含所有所选项。即便标签相同，最大值表也没有记录各计时项的具体 rank、重叠关系和消费者，`exclusive_ms` 与 `exposed_ms` 保留为空。

可重复指定 `--require`，如 `python3 "$s/measurement/megatron_steps.py" --require skipped --require grad_norm --require loss train.log`。某行缺少指定字段时返回错误，不输出部分结果。参数只要求存在观测，零梯度或跳步仍按原值输出。再用 `compare_updates.py` 检查区间连续性、是否跳步和用户选定的比对项。判定真实更新时还需核对框架中成功标志的来源和旁路。

传入 `--expected-total "$declared"` 可逐行核对 `iteration i / N` 的分母并输出 `total_iterations`。从对应作业的启动参数取得预期总步数。长参考与短候选分别传各自的总步数，不能用共同计时窗口的末步代替。此项检查也适用于日志片段，完整步数和连续性仍需另外核验。

也可以显式传入同一次运行的多个日志路径，如 `python3 "$s/measurement/megatron_steps.py" node0.log node1.log`。结果依次保留每条迭代的来源 `source` 和行号 `line`，没有迭代的文件不产生记录。所有文件都无记录、存在无效数值或文件不可读时返回错误。同一步在多处出现时不自动去重。核实输出 rank 和窗口后，选取可比的单份序列做统计。

`performance.py` 可直接读任意来源的逐步 JSON Lines，按 `iteration` 闭区间计算。时间来自 `step_ms` 之和或显式传入的同窗口墙钟 `--elapsed-ms`。对每一步，将单卡 `tflops_per_gpu` 乘以对应的 `step_ms`，求和后除以窗口总毫秒数得到单卡平均速率。再除以同精度单卡峰值 `--peak` 并乘 100 得到 `mfu_percent`。计算前核实每个速率与步时覆盖同一步，框架的 FLOPs 统计符合任务规定。无法核实时只报告按日志折算的结果和缺口。

每步的总位置数用 `positions`，对应 `positions_s`。从实际掩码核实的有效数用 `tokens`，对应 `tokens_s`。只有总位置数时省略 `tokens`，禁止用总位置数填补缺测。两个字段同时提供时按步检查有效数不超过总数。工具只统计传入的数字，样本、掩码和运行来源由调用者核对。

## 逐次启动的墙钟与卡时

准备本轮全部启动清单，同一方案的重试用不同编号。按每次启动的预期节点填入同一时钟口径的纳秒时间戳。没有回执的节点仍列出，值用 `null`。部分回执只把缺失字段写成 `null`，保留已知的开始时间或退出码。可从 `command_receipt.py` 的 `submitted_ns`、`finished_ns`、`returncode` 取数。若原始时间戳是最多九位小数的秒数字符串，可用 Python 的 `int(decimal.Decimal(raw_seconds) * 10**9)` 转换，避免先转浮点数损失精度。

```bash
python3 "$s/measurement/attempt_times.py" <<'JSON'
[
  {"id":"first","device_count":2,"nodes":{"x":{"start_ns":0,"end_ns":900000000,"exit_code":1},"y":{"start_ns":100000000,"end_ns":1000000000,"exit_code":1}}},
  {"id":"retry","device_count":2,"nodes":{"x":{"start_ns":2000000000,"end_ns":4000000000,"exit_code":0},"y":{"start_ns":2100000000,"end_ns":3900000000,"exit_code":0}}}
]
JSON
```

每次按最早开始到最晚结束期间整组占用计算。例中两次合计 6 设备秒。缺时间的尝试保留编号和缺测节点，完整尝试的小计为 `known_device_ns`，总卡时 `total_device_hours` 留空。退出状态不参与计费筛选。工具不扫描目录，无法识别未列出的尝试、跨机时钟偏差或共享设备的重复计费。与提交记录和归档回执逐项对账，变更资源规模时按实际占用分段统计。另列从提交到首步、可比结果及本轮首次反馈的时间。

原生报告的 `measurements.json` 在整轮和 `device_groups` 各组内分别给出 `device_hours` 总量、`known_device_hours` 已知小计和 `incomplete` 未计入的作业编号。历史补写记录只保留账本引用和原报退出码，不能充当原生端点的时间证据。只要有一项缺测，总量就留空。没有任何作业的时间可核实时，小计也留空。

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

输出逐对 A 减 B 的步时差、实际顺序、各自均值与极差。步时降幅使用 A 的均值作分母，等工作量吞吐增幅使用 B 的均值作分母。工具不指定对数、顺序或收益阈值。独立复跑没有配对项时，用 `performance.py` 单列，保留对应交付版本的摘要。不能将它一并算入配对均值。

部分作业还在运行时，可将配对编号和已取得的测量分开提供。每条测量用 `ref` 标出含实测数据的记录版本或独立证据位置。例如 `observations.json` 包含以下三条示例测量。

```json
[
  {"id":"a1","arm":"A","ms":12,"ref":"run/a1@2"},
  {"id":"b1","arm":"B","ms":7,"ref":"run/b1@2"},
  {"id":"b2","arm":"B","ms":9,"ref":"run/b2@2"}
]
```

```bash
echo '[["a1","b1"],["b2","a2"]]' | python3 "$s/measurement/paired_stats.py" --observations observations.json
```

结果按指定次序带回每对的实测值和来源。第二对缺少 `a2`，差值为 `null`。补齐后按原编号重算。工具仅连接给定的编号，不访问账本，也不验证来源内容、提交顺序或可比性。

## 使用 measurement/parameter_identity.py 采集参数切片

从模型的逻辑坐标独立列出要核对的切片和副本。每个作业记录配置、代码版本、采集位置、物理 rank 到分片和副本的映射。将 `scripts/measurement` 加入导入路径。在每个对应的观测位置，对调用者已经切好的 PyTorch 张量执行 `capture`。

```python
from parameter_identity import tile, capture, align

spec = tile("layer.weight", phase="before_first_use", replica="dp0",
            global_shape=[128, 64], offset=[32, 0], shape=[2, 64])
# 本例的本地分片从全局第 32 行开始，覆盖完整的列。
record = capture(spec, local_weight[:2, :])
# 在控制端汇合两次作业的记录。采集前独立保存 expected_tiles。
result = align(expected_tiles, records_a, records_b)
```

同一坐标在不同布局中可能由不同 rank 持有。按公共边界切块，分别记录每个副本。工具不推断分片方式、不拼接摘要。构造结束、载入后和首次使用前分别标记 `phase`。在两端同阶段比较。若要核实中途覆写，沿同一逻辑切片对照原始记录的阶段与摘要。

`different` 为 `null` 表示至少一端缺测，空列表只表示该切片的类型、字节序、长度和摘要相同。计划内两边都没采到的切片仍会列出。两端缺少整个采样计划时无法检出共同遗漏。采样会同步设备并在主机读取选中数据，安排在计时外。用 `sampled_bytes` 记录实际采样量，重叠切片分别计数。采样未覆盖的参数不能据此判定。

### 比较切分边界不同的张量

例如同一张量按行从四片改为八片，两个布局先约定相同的逻辑坐标。核实全局名称、阶段、轴顺序、填充和副本映射。下面示例只适合真实的连续行切分。

```python
from parameter_identity import tile, common_tiles, capture_shard, align

region = tile("embed", phase="loaded", replica="dp0",
              global_shape=[16, 8], offset=[0, 0], shape=[16, 8])
left = [dict(region, offset=[r, 0], shape=[4, 8]) for r in range(0, 16, 4)]
right = [dict(region, offset=[r, 0], shape=[2, 8]) for r in range(0, 16, 2)]
plan = common_tiles(region, left, right)
# 每个进程根据实际持有的分片选择 local_spec，按逻辑轴传入去填充的 local_tensor。
local_records = capture_shard(local_spec, local_tensor, plan)
# 将两次作业各分片的 local_records 分别展平。
result = align(plan, records_a, records_b)
```

逐项看 `coverage[].full_tensor_compared` 和 `rows[].different`。前者只回答是否覆盖该逻辑张量，后者才回答内容是否相同。抽样、单个张量或一个副本不能证明整个模型初态相同。融合权重、专家编号和非连续切分先核实映射。

## 直接采集微批并从原日志汇合

只适用于每个报告者同时看见完整本地输入和实际损失掩码，且全局样本按微批、数据并行 rank、本地行连续分发的任务。通过 research 暂存 `["batch_identity", "observations"]`，在真实调用位置分别接入下列片段。先核对训练分支、逻辑编号和进程身份。无需在训练内做跨卡收集。

```python
from batch_identity import BatchCapture
from observations import emit

trace = BatchCapture(rank=global_rank, dp_rank=dp_rank, dp=dp_size,
                     micro_batch=mbs, micro_batches=nmb, seq_length=length)
# 更新编号从 1 起，逻辑微批编号从 0 起，不能用重计算或流水线调用次序代替。
trace.inputs(step, mb, batch)               # tokens, labels, loss_mask, position_ids
trace.loss(step, mb, used_mask, num_tokens)  # 实际损失处、归约前的掩码和框架分母
trace.finish(step, updated=optimizer_succeeded, initial_id=verified_initial_id)
# 计时结束后在各报告进程输出一次，保留在原始作业日志内。
for record in trace.events():
    emit(**record)
```

采集保存张量副本，内存随步数和行数增长。核算两边的采集开销，完成后释放实例。只读实际的优化器成功信号。框架分母不能用同一掩码自行求和替代。没有可核对的全局初态标识时省略 initial_id。不能用 seed 或局部权重和代替。每个 DP rank 至少有一个固定报告者，其余 TP 副本如有上报需一致。重排后各微批仍须保留原始编号。切分行、变长批次或输入与损失分处不同流水线阶段时，用下节接口按实际分片另行还原。

`measure.training` 调用 [replica_updates.py](../scripts/measurement/replica_updates.py) 对来自各端的 `replica_microbatch` 自动核对和汇合，逐微批核实分母，去重并校验副本，再按全局顺序比较。看 `evidence.replica_observations` 中各报告者、原始行范围和掩码变化。它只证明已观测的范围。不要同时发同一步的全局 update。计时与 loss 的真实打印跨度需在实际记录端单独观测。

### 核实逐步全局损失

训练入口若能在日志累计之前取得同一损失项的全局归约值，可由一个汇总进程在计时后为每次更新发一条独立记录。先从代码和本次运行核实归约范围、全局分母、覆盖步数及更新身份。各 rank 数值相同不能单独证明全局归约已发生。

```python
emit("update_loss", iteration=i, reduction="global", loss_steps=1,
     reported_tokens=actual_global_denominator, value=global_step_loss)
```

跨端每步只能有一条，按示例字段上报，必须有同一步更新成功的证据，分母要与更新记录相符。两个作业都提供时，逐步数值核验取 update_loss。查看 `evidence.loss_observations` 中并列的实际值、打印值，以及 `update_loss_sources` 中的端点、行号与日志流。只有一侧提供时拒绝混比。两侧均未提供时沿用打印值，注意累计范围。

若 `log_span` 证实打印的是单步损失，Megatron 打印值和独立观测值必须在末位舍入精度内一致，JSONL 数值须一致。打印跨度未知时保留两者及其来源，不能把局部 rank 损失、累计均值或差分推算值当成全局单步证据。[累计跨度](native.md)逐步记录。所选计时窗仅允许单步计时，累计损失必须另有独立逐步全局观测。

## 使用 measurement/batch_identity.py 采集样本和掩码

```python
from batch_identity import sample_rows, merge_batches

rows = sample_rows(cpu_batch, seq_length)
# replicas 为同一次更新收集的 (数据并行 rank, 此 rank 按微批顺序拼接的 rows) 列表
identity = merge_batches(replicas, dp=dp, micro_batch=mb, micro_batches=count)
```

`sample_rows` 需要 NumPy 和尚未分片的 CPU 张量。输入键为 `tokens`、`labels`、`loss_mask`、`position_ids`，形状均为 [batch, sequence]。`loss_mask` 中每个元素必须等于 0 或 1，全 1 行与全 0 行均为二值。仅检查行最小值与最大值会误拒这两类行，也会漏掉中间的小数。二值检查与整步是否存在有效更新分开核实。

在原迭代器返回批次后直接调用 `sample_rows` 计算逐行摘要，保持迭代器身份、消费次数和批次对象不变。`merge_batches` 只适用于按微批、DP rank、本地行连续分配的管线，校验副本一致性并去重。其他形状、加权掩码或数据分发规则应按真实语义独立观测。输入侧摘要无法证明后续变换和最终掩码正确。

跨布局比对时，分别按各自的 DP 大小和微批参数还原同一次更新的全局顺序，再比较 `sample_id`（输入和标签）、`mask_id`（掩码和位置）及有效计数。rank 和微批编号用于还原顺序，直接把这些编号写入摘要会把重分片误判为换样本。按内容排序又会漏掉样本顺序变化。

若输入和标签由不同流水线阶段消费，可用 `align_stage_rows` 还原同一步的逐行对应关系。每个字段独立提供 `(逻辑 DP rank, 逐行摘要列表)`，同一字段的副本须一致。按各自的布局分别调用，逐行比较返回的字典列表。物理卡顺序可以不同，重复样本会按出现次数保留。

```python
from batch_identity import align_stage_rows

rows = align_stage_rows(
    {"input": token_replicas, "label": label_replicas, "loss_mask": mask_replicas},
    dp=dp, micro_batch=mb, micro_batches=count,
)
```

调用前按实际调度还原各阶段的逻辑微批顺序。工具只对传入的字段做连续分片还原，无法推断缺失的字段、整批摘要中的行或未知调度顺序。

### 核对实际参与损失的二值掩码

在实际计算损失的分支，找出覆盖所有过滤条件的最终掩码。确认行与输入样本对应，在缓存被复用前取证。以 PyTorch 为例，`pending` 是本进程持有的列表，`key` 记录运行、步、微批、DP rank 与调用位置。

```python
from batch_identity import snapshot_loss, read_loss, merge_update
from observations import emit

# 在同一损失调用中保留原生计数与掩码，先于缓冲区复用或跨进程归约
pending.append((key, snapshot_loss(effective_mask, num_tokens)))

# 在计时窗口之外读回
for key, saved in pending:
    observed = read_loss(saved, seq_length)
    write_observation(key, observed)  # 使用本轮自己的记录接口
pending.clear()

# 输入为 [(dp_rank, 该步按微批拼接的 sample_rows 输出), ...]
# 损失为 [(dp_rank, 该步按微批排列的 read_loss 结果列表), ...]
observed = merge_update(input_replicas, losses=loss_replicas,
                        dp=dp, micro_batch=mb, micro_batches=count)
# 只在持有整步记录的进程输出一次，补上真实初态、更新序号和结果
emit("update", **observed["fields"], iteration=iteration,
     initial_id=initial_id, updated=optimizer_updated)
```

`merge_update` 分别校验输入和损失端同一逻辑 DP rank 的副本。它按微批、DP rank、批内行顺序重建整步。先还原顺序、切分和计数范围，再合并。返回的 `changed_rows` 是最终掩码与输入掩码不同的全局行号，从零开始。差异是否符合训练语义由 Agent 核实。`denominator_mismatches` 列出分母不一致的微批，即使误差相互抵消也会保留。缺少损失端观测时不从输入推测最终掩码。分母核对有差异时 `fields` 不提供已核实的 `reported_tokens`。保存原始观察和差异明细，供复核使用。

`snapshot_loss` 保留两份独立副本，避免在计时窗口内读取设备标量。`read_loss` 支持二维掩码或按样本连续展平的一维掩码，分别返回每行摘要、掩码有效数 `mask_tokens` 与框架原生计数 `reported_tokens`。二者范围相同时逐项核对，若分母已经跨分片聚合，先还原其归约范围。只有掩码时可直接使用 `loss_mask_rows(mask.cpu(), seq_length)`，把原生分母标为缺测。由掩码重新统计的数量不能作为独立的分母证据。以上函数均不插入训练钩子。

按调用身份检查缺失、重算和副本，再比较 `loss_mask_id`、`samples`、`positions` 与 `tokens`。这里的摘要只覆盖掩码，先验证二值再统一成字节，因此能识别总数相同但位置改变的情况。保持 `sample_id` 的独立核对。传入可供 NumPy 读取的 CPU 张量，若源类型是 BF16，可无损转为 FP32。分片需按真实顺序重组，行序改变、加权损失或隐式过滤需另行核对。记录取证的显存和时间开销，单独探针的结果只能归到该次运行。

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

默认两份文件均应恰好覆盖含预热的指定范围。两次运行长度不同时，保留完整文件，用 `--reference-last` 和 `--other-last` 分别声明实际应完成的末步，未指定的一侧沿用 `--last`。工具先检查两侧从 `--first` 起到各自末步的连续性、未跳步、字段有效性和指标有限性，再对 `--first` 至 `--last` 的共同前缀逐步比对。输出的 `validated_last` 和 `comparison` 分别记录两侧校验终点和实际比对区间。性能计时窗口另用 `performance.py` 指定。

比对时检查 `--equal` 列出的字段完全一致、绝对误差不超过 `atol + rtol × |reference|`。工具先按输入的十进制数判断容差，再将误差和界限转成浮点数输出。边界处读取 `within_tolerance`，避免用显示值重新判定。可换指标或增加任意身份字段。返回 0 表示所查字段一致且误差在容差内，1 表示存在差异，2 表示输入缺失或无效。输出每步差异和最大绝对误差。

`--equal` 只读取顶层字段。若值是列表或对象，工具比较完整 JSON 值，内部相同的 `null` 也会相等。需核验的摘要可单独提为顶层字段，写入前按调用方的数据格式检查内容和覆盖范围。

## 局部微基准

将 `measurement/microbench.py` 放入导入路径。传入同一输入条件下的两个可调用对象。

```python
from microbench import probe

stats = probe(original, candidate, inputs, compare, synchronize,
              signature=shape, warmup=warmup, repeats=repeats)
```

`inputs()` 返回 `(args, kwargs)`，每次交替顺序，复制输入并调用 `synchronize()`。`compare(a,b)` 在不等价时抛错或返回假。可传入 `clone` 及提供 `reset()`、`peak_bytes()` 的 `workspace`。输出中位数和原始样本，不外推整步收益。
