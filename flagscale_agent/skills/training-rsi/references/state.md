# 版本记录与关联查询

## 专用会话

`plan_status()` 返回实际数据库路径与 task 标识。专用会话自动初始化本轮数据库，不要再次 create。以下为工具参数示例，编号、指标与命令由 Agent 选定。数据和数值只演示接口。

```json
{"action":"record","kind":"issue","id":"lag","data":{"summary":"哪条依赖推迟首次消费？"}}
{"action":"record","kind":"prediction","id":"trial","investigation":"lag","sources":["issue/lag@1"],"data":{"metric":"step","unit":"ms","window":[4,5],"value":120}}
```

正式训练优先按[原生工具用例](native.md)调用 experiment 和 measure。状态对象通过 state/search_objects.py 校验引用并投影，独立使用时 validate 从标准输入接收含 kind 和 data 的对象，board 接收版本记录数组。默认展示各对象当前版本，较早的输入用 older_inputs 标识。用 related 查询某个历史版本实际支撑过哪些实验。

## 问题的发现、拆分和接续

用 `question` 记录一个可持续研究的差距。用 `investigation` 保持研究线和委托的对应。主 Agent 新建问题时默认沿用问题 id，Worker 在本次调查中可以创建多个问题。把已有问题交给研究者继续修订时，给出同一个 investigation 和问题的精确版本。跨线复核可关联其他问题，不改写对方的判断。

下面是可按顺序传给 `research` 的参数示例。假设和现象均为演示。按现有证据选填字段，预期可以是范围或待验证的参照，判断和状态使用自己的措辞。

```json
{"action":"question","id":"arrival","data":{"question":"谁推迟了同一步的首次消费？","problem":{"levels":["distributed"],"scope":"同组同微批","expectation":"各端生产者相近时间就绪","observation":"某个 rank 晚到","gap":"就绪时间差超过平常波动","potential":"取决于其他未完成分支","hypotheses":{"skew":{"claim":"专家分配不均","prediction":"均衡分配后尾部缩短"}}}}}
{"action":"question","id":"work","data":{"question":"专家实际工作量为何不均？","problem":{"levels":["model"]},"relations":{"split_from":["question/arrival@1"]}}}
{"action":"question","id":"tile","data":{"question":"相同 token 数下是否存在尾块损失？","problem":{"levels":["kernel"]},"relations":{"split_from":["question/arrival@1"],"related_to":["question/work@1"]}}}
{"action":"evolve","ref":"question/arrival@1","data":{"problem":{"hypotheses":{"skew":{"test":"保持 token 总量与实现一致，回放两种分布"}}},"next_test":"对齐专家形状与等待区间"}}
{"action":"questions","ref":"question/arrival@2"}
```

- `problem.hypotheses` 按自选名字分组。问题和各个假设都可用 evidence、counterevidence 数组引用 evidence、measurement、comparison、profile 或 settled 精确版本。把预测和机制判断放在假设内，正式数值预测另写 prediction。引用自述不会把它变成测量。
- 一个问题可以只含若干竞争假设。需要单独追踪时，新建子问题并用 split_from 引用父问题。related_to 表示有待检验的联系。共同解释得到支持后，可在新问题的 merged_from 中列出至少两个不同的原问题，例如 `{"merged_from":["question/work@1","question/tile@1"]}`。在 judgment 中写依据，在 gaps 中保留未解释部分。关系仅绑定所引版本，原问题、负责人、状态和委托都保持原样。
- `evolve` 用 ref 中的版本做并发检查。对象递归合并，数组整体替换，null 删除字段。撤回合并可传 `{"relations":{"merged_from":null}}`。保留上版问题内容和显式观测来源，顶层 sources 传新数组可替换这些观测来源。嵌入 problem 和 relations 的引用随对应字段重新绑定。需要再次引用的方案、作业或回执显式列入 sources。旧委托、授权、自动回读请求不会重发。普通 question 修订仍使用 expected，保留原来的全量写入语义。
- 暂缓或重开时可改 status、reason、revisit 和 next_test。例 `{"action":"evolve","ref":"question/arrival@2","data":{"status":"暂缓","reason":"其他分支仍更晚到达","revisit":"更换并行布局后复核"}}`。状态文字不触发派单。手动研究可用 watch 订阅，分层研究自动跟进本线产物。
- `questions` 不带 ref 时显示调查内的当前问题。传精确版本查看该版原文、timeline、当前邻接关系和 changed_sources。timeline 中的 hypothesis_changes 记录每版新增、修改或移除的假设名称，可按版本展开原文。origin 与 target 保留原始引用，target_current 标识目标此刻的可见版本。优先核实修订，不能将旧关系直接套用到新结论。自动上下文只送简短描述和假设数。

收到 Worker 回执时，`question_inputs` 是委托引用的问题，`revised_questions` 给出其后修订。用 `read_only_query` 读取对应版本的自述，结论仍需核实。答复异议时，`question` 或 `record` 与同传的 `review_ref`、`review_response` 一起写入或回滚。重试同一个 `write_id` 时保留原答复和引用。后续作业可在 `sources` 明确关联问题修订、测量或提交版本。数值参考本身不表示接手了这次调查。

本轮用 investigation 标识长期研究线。Researcher 的 delegation 记录带稳定的 session_id，等于主 Agent 在 team 看到的 to。每次委托各有独立任务编号、输出路径和回执。后续委托恢复原会话，新增上下文只带本次来源、本人记录、相关实测和修订。用 research(handoff, after=回执版本) 展开本次交付，用 research(handoff, investigation=问题编号) 查历史索引。个人 checkpoint 仅用于本次委托内恢复。换轮需要保留的判断和依据应写进公开产物与 handoff。

研究者自己将问题从旧版修订到新版时，在新记录的 sources 引用旧版本和本次支撑修订的证据。回执中 `revisions_in_report` 标出此次交接本身完成的更新。未关联的旧版结论、其他人后续修改的输入仍会触发 `revised_inputs`，应先核对最新原件。收到的 `predicted` 保留步时预测区间，`observed_peak_envelope_bytes` 和 `predicted_peak_envelope_bytes` 各自按来源给出所含设备数、最低下界和最高上界。具体设备、预测命中与残差须查原件。

手动调查需要实测回传时，在 report_result 的 handoff.watch 里列出精确版本。提交作业用 sources 直接引用该版本。failure 通过 observer 终态确认，测量须同时关联提交和终态，图须能追溯到所采作业。运行中的研究者接收关联增量。委托交回后，按有效订阅接续原会话并分配新输出目录。主 Agent 追问保留原订阅及其用途限制。已列入交接证据的结果不触发重复派发。遇到 revised_inputs 先核对更新，再决定是否手动接续。

专用会话的 `observer` 和 `runtime` 留给系统回执。外部脚本用真实身份记录进度或独立证据。原生作业终态缺失时用 `experiment(action="collect", id="…")` 核对。无法找回远端原件时保留缺口。自定义后端的终态接口见下文。

~~~json
{"action":"record","kind":"issue","id":"consumer","sources":["measurement/ref@1"],"data":{"question":"哪个依赖推迟了这一更新的消费？","scope":{"rank":[0,3],"step":4,"stage":"forward"}}}
{"action":"record","kind":"evidence","id":"counter","investigation":"consumer","sources":["issue/consumer@1","settled/trial@1"],"data":{"summary":"异常帧只取自失败作业","scope":{"rank":[3],"stage":"forward"}}}
{"action":"related","ref":"evidence/counter@1","upstream":true}
~~~

`evidence_scopes` 按原始版本列出作业、终态退出码、测量全长和计时窗口等已记录的事实。issue、point 和 evidence 的 `data.scope` 是自由描述，展示为 `declared_scope`。相同步号或阶段名不会自动关联两次运行。需要核对测量原件时仍应调用 verify。工具不推断异常位置是否影响另一次运行的关键路径。

### 自定义执行后端

以下为仅在需要自定义后端时使用的持锁 Shell 提交示例。先按任务核验设备和互联，原子取得 lease，owner 和 devices 必须一致。command 从本轮根目录执行，保持前台直到每端退出。运行脚本由 Agent 编写，包含实际加载身份、各端回执和逐步更新取证。不要把密钥放进命令。

```json
{"command":"python3 launch.py","attempt":{"id":"trial","investigation":"lag","devices":["device-id"],"owner":"lease-owner","endpoints":["node-a"],"sources":["prediction/trial@1"]}}
```

本地观察者生成 `attempt/trial@1` 和 `process/trial@版本`。等待用 `research(action="wait")`，可设 seconds。真实提交、每端终态和成功更新另行核对。若要在作业中主动投递进展，可在本轮 Mac 启动脚本中用下方 records.py append，链接 `attempt/trial@1`。也可以把进度作为 JSONL 逐行追加到命令环境变量 `FLAGSCALE_PROGRESS` 指向的专属文件。每条包含 `attempt`、`endpoint` 与 `status`，可附上成功更新编号或证据指针。命令环境变量 `FLAGSCALE_ATTEMPT` 给出本次尝试编号。进度条目只代表启动器报告的事实，正文不会被直接视为指令。非法或错号的行会产生 stream_error。

每端终态文件应为本轮工作区内的独立 JSON，如 `{"attempt":"trial","endpoint":"node-a","terminal":true,"exit_code":0}`，并保留可复查的原始证据。主 Agent 阅读每个节点退出证据后，用实际本轮文件登记终态，禁止在未查清状态时填占位文件。

```json
{"action":"record","kind":"settled","id":"trial","data":{"endpoints":{"node-a":"search/trial/node-a.exit.json"}}}


```

正式测量要求每端用 command_receipt.py --endpoint 在实际运行端采集，原样回传 exit.json 和同目录 output.log。简式终态只用于排查。调用 measure 后可用 research 的 compare 核对，残差为实测减预测。传入 reference 可另算实测减对照。metric、unit、window 必须一致。时间顺序按本地账本时间与提交引用标记，无法证明测量在远端发生的准确时间。计算结果不能代替初态、样本、工作量和版本的可比性检查。

原生看板和新测量通知展示 `scope`。compare 和 measurements.json 的 `scopes` 按测量版本列出对应的全长、计时范围、数值对照与日志覆盖，详见[测量工具](native.md)。这些摘要从当前记录派生，不改变测量版本。核对版本变化时仍需查看 `needs_recompute` 和上游引用。

用顶层 `sources` 列出本条记录依据的版本。若通过 research.record 把版本数组放入 `data.sources`，其中确切的 `kind/id@版本` 也会校验存在性并与顶层引用去重合并，返回 `linked_sources`。文件名等其他内容保留为原始数据。看板的 `unlinked_sources` 标记旧记录中只写在内容里的版本，不能视作已建立的依赖。核对后按需用原 id、expected、完整 data 和 sources 写新版本。

`research` 的 `write_id` 可用于同一作者以相同内容重试。重写同一数据项传旧版本号 expected。修订记录使用新版本，自动关联的调查收到变化。指定来源的提交、测量和反馈可沿链接回查。外部脚本没有来源的记录仅保证主会话可见。

## 独立使用记录工具


`s` 指向 Skill 的 `scripts`。`state/records.py` 只依赖 Python 标准库。`state/links.py` 只读导出的 JSON，二者均可单文件运行。下列例子在一个新的本地临时目录内演示，示例数据只说明工具接口。

## 新建和追加

```bash
# 先进入本轮已核实的可写目录
work=$(mktemp -d "$PWD/state.XXXXXXXX") || exit 1
db="$work/state.sqlite"
task="example-$(basename "$work")"
records() { python3 "$s/state/records.py" --db "$db" --task "$task" "$@"; }
records create
records append --write-id w1 --author main <<'JSON'
{"kind":"plan","id":"A","data":{"configuration":"a.json"}}
JSON
records append --write-id w2 --author experiment <<'JSON'
{"kind":"run","id":"R0","links":{"start":["plan/A@1"]},"data":{"trace":"capture.json","rank":0}}
JSON
records append --write-id w3 --author researcher <<'JSON'
{"kind":"point","id":"X","links":{"source":["run/R0@1"]},"data":{"observation":"发送晚到","event":"capture:37"}}
JSON
records append --write-id w4 --author researcher <<'JSON'
[
  {"kind":"plan","id":"B","links":{"parent":["plan/A@1"],"points":["point/X@1"]},"data":{"configuration":"b.json","priority":"先测","reason":"可隔离发送开销"}},
  {"kind":"plan","id":"C","links":{"parent":["plan/A@1"],"points":["point/X@1"]},"data":{"configuration":"c.json","priority":"待补证"}},
  {"kind":"prediction","id":"B","links":{"plan":["plan/B@1"]},"data":{"step_ms":12.3,"peak_bytes":{"0":8000}}}
]
JSON
# 用示例文件模拟解析器输出。实际运行直接传本次解析产物。
printf '%s\n' '{"step_ms":14,"peak_bytes":{"0":8500}}' > "$work/r1.json"
records append --write-id w5 --author experiment --attach-json observed "$work/r1.json" <<'JSON'
{"kind":"run","id":"R1","links":{"plan":["plan/B@1"],"estimate":["prediction/B@1"]},"data":{"log":"r1.log"}}
JSON
records append --write-id w6 --author researcher <<'JSON'
{"kind":"prediction","id":"B","expected":1,"links":{"plan":["plan/B@1"],"basis":["run/R1@1"]},"data":{"step_ms":13.8,"peak_bytes":{"0":8600}}}
JSON
```

- `create` 独占创建文件，父目录须存在。`--task` 绑定本轮唯一标识。恢复时沿用原路径和标识。数据库留在支持 SQLite 文件锁的本地磁盘。并发写入通过事务串行化，文件权限和 Worker 授权由调用方管理，`--author` 仅用于记录来源。
- `kind`、`id` 为任意非空名称，保留 `/` 和 `@` 用作引用分隔符。`data` 是自定义 JSON 对象。`links` 的关系名由调用者定义，值是精确引用数组。可引用已保存或本批内的 `kind/id@version`。引用未找到、版本冲突或同批重复键时整批回滚。
- `expected` 是写入时该键应有的旧版本号。新键从 0 开始，可省略。更新时传旧版本号及完整的 `data`、`links`，版本自动加一。未重传的字段不会继承，历史版本仍在。每批生成一个全库 `revision`。若整批依赖某次快照，可加 `--if-revision N`。
- 同一任务的每次新写入使用唯一 `--write-id`。写入响应丢失时用原编号、原作者和原内容重试，可取回原回执。写入冲突时重新读取、核对差异后用新编号提交。该机制只为数据库写入去重，不处理外部作业。

## 从本地 JSON 导入证据

`append --attach-json 字段 文件` 用于单条记录，标准输入仍提供记录对象。上例在 `data.observed` 中保存 `path`、原始字节的 `sha256` 和解析后的 `value`。同一命令可为不同字段重复指定文件。工具只读命令行明确给出的文件，不从输入记录中解析文件路径。目标字段已存在、文件是符号链接或 JSON 对象有重复键时写入失败。

只附加本轮授权、可分享的小型解析结果。大日志保留在原处。原文件后续变化不会修改旧记录，重试同一次写入需要文件路径和字节不变。用 `records history --kind run --id R1` 读回导入值。文件摘要能识别来源版本，解析方法和实际运行身份仍需对照原始回执核实。

## 快照、导出和追溯

```bash
records snapshot
records snapshot --index-only
records snapshot --kind plan
records snapshot --at 4 --kind prediction --id B
records history --kind prediction --id B
records history --ref prediction/B@1
records history --after 4 --at 6 --index-only
records history > "$work/history.json"
records history --index-only > "$work/index.json"
python3 "$s/state/links.py" run/R1@1 outgoing < "$work/index.json"
python3 "$s/state/links.py" run/R1@1 outgoing < "$work/history.json"
python3 "$s/state/links.py" point/X@1 incoming --kind run < "$work/history.json"
python3 "$s/state/links.py" plan/B@1 shared --relation points --kind plan < "$work/history.json"
```

`--index-only` 只返回各条记录的类型、版本引用、写入修订和显式关联。可用全历史索引追溯稀疏或较大的记录集，再按引用的修订、类型、编号取回原文。例如索引里 `prediction/B@1` 的 `revision` 为 4，可用 `records snapshot --at 4 --kind prediction --id B` 核实。快照可能省略被引用的旧版本。不要用索引替代交付所需的完整历史。

`snapshot` 取同一修订时刻各键的最新版本。`history` 包含截至该修订的所有版本。两者支持 `--at`、`--kind`、`--id`，默认按写入顺序输出。示例中第 4 次提交时 B 的预测是 12.3 ms。第 6 次提交后最新预测为 13.8 ms，R1 仍引用第一次预测。

`history --after 4 --at 6` 只返回第 5 和第 6 次提交的全部版本。省略 `--at` 读到本次查询开始时的最新修订。按原子批次返回，同批的多条记录共享修订号。增量索引不含区间外的引用目标，跨区间追踪用完整索引。`history --ref prediction/B@1` 精确读取指定版本，找不到或不在查询区间时返回空列表。带 `--ref`、`--kind` 或 `--id` 的查询只覆盖选中范围，不能据此将其他记录标为已读。

`revision` 表示库内提交顺序。`created_ns` 是控制端写入该批记录时的 Unix 纳秒时间，不能代替运行端的启动时间。用提交前保留的修订号查询 `snapshot --at`，可以查明当时已存在哪些版本。跨机比较墙钟时还需考虑时钟误差。

给 `links.py` 传入未过滤的完整历史。`outgoing` 查引用的上游证据，`incoming` 查下游引用者，默认沿显式边递归，`--direct` 仅取相邻记录。`shared` 查直接引用了同一版本的其他记录，返回共同引用。`--relation` 可重复指定以过滤边，`--kind` 过滤输出。不同版本之间仅按实际写入的链接连通。多个版本共用证据时可分别查询，避免把旧的结果误归于新版。
