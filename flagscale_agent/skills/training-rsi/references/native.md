# 原生工具用例

下面的 JSON 分别是原生工具的调用参数。示例中的路径、编号、窗口和误差需替换为本轮实际值。工具只在 TrainingRSI 会话中注册。脚本仍可在数据所在机器独立使用。

## Profile 分层研究

首条任务单独写一行 `启用 TrainingRSI 分层研究，单次后台委托超时 120 分钟。`。优先用 step 构图回放或 summary 登记远端摘要。只有单个 Chrome trace 时，调用 profile 的参数可写为

~~~json
{"action":"trace","input":"search/profiles/capture-rank0.json.gz","sources":["settled/capture@1","measurement/start@1"]}
~~~

主 Agent 的 `purpose="profile"` 作业各端正常退出后，如本轮将单文件原子落到 `search/profiles/<作业ID>-rank0.json.gz`，主循环也能按同名作业自动登记。已有明确绑定的回执时跳过自动导入。其他路径仍用上面的 trace 入口。

原始事件的累计时间只用于找线索。单文件不证明跨 rank 等待。主 Agent 登记实采回执后 Harness 自动派发。按模块和通信类别的累计设备时间选取初始热点。主 Agent 按实际执行模块和其他有价值的热点调用 research 补充调查对象。任一类别可单独补充。

~~~json
{"action":"survey","ref":"profile/example@1","modules":["full_attention","moe.router","moe.token_dispatcher","moe.experts"],"kernels":[{"name":"gemm","shape":[256,4096,1024]}]}
~~~

自动调查者在本地独立目录交付。首次清点缺标签对象时，在 report_result 的 handoff 里增加 `"modules":["moe.router","moe.token_dispatcher","moe.experts"]` 或 `"kernels":["实际热点符号"]`，按本次委托的层级二选一。evidence_refs 必须列出所给 Profile 版本。自建取证记录若直接引用该 Profile，且同时列入 outputs 和 evidence_refs，将随新委托发给研究员。无法确认时改填 inventory_gap，说明缺少的证据和补采方法。只有通过验收的清单触发自动派发。

清点者的委托会附上 [模型层模板](../research_scopes/model.yaml)。例如 `moe.router.routing_topk` 与 `moe.router.gating` 都归 `moe.router`。原始标签仍可从 Profile 或清点回执查到。只有 `TopK` 时，先用调用栈定位所属模块。未知 Block 可用自定名称，另把边界证据放入 outputs。主 Agent 可用 survey 补充单元，或用 investigate 显式开独立子课题。

将方案提交到共享搜索状态，实验提交时直接引用采纳版本。交接无需手填 watch。主循环收到匹配的新证据时，重新派给原研究线，保留其他尚未返回的方案。同一采样后补图时，引用同一 settled 或直接引用既有 profile 版本。同一研究线恢复原会话。新委托单独授权，其他研究员仅按来源读取公开交付。派发失败且没有签发合同的对象，可用同一 survey 参数安全重试。

## 主 Agent 追问同一位研究员

`research(action="team")` 按调查列出稳定地址 to、研究对象 target、状态、委托数 turns 和最新回执。也可直接用 workflow 的 new_reports[].reply_to，或按研究员写入的候选、问题、优化点、预测、证据或公开回执精确版本寻址。多人共用的 Profile 无法定位作者。

~~~json
{"action":"message","ref":"candidate/local@1","message":"如果上游发射提前，哪个依赖仍能挡住首个消费者？"}
~~~

用 research(wait) 等回执，通过 research(handoff, after=回执版本) 查看回答。进一步追问可按原地址附上新证据。

~~~json
{"action":"message","to":"0123456789ab","message":"这次反例是否符合你的预期？","sources":["measurement/check@1"]}
~~~

- 同一研究员串行处理消息。研究员忙时先返回 queued，重启后保留队列。交付后 waiting 表示可继续追问，原进程可以退出。上下文按原会话恢复，旧权限、验收和写目录失效。会话缺失或损坏时核查失败回执，禁止换人冒充接续。
- 重试相同消息返回同一条记录。需要再次提出相同问题时换一个 write_id。证据版本过期时检查 workflow 的 error，核实后另发新问题。回答追问不会取消或扩大旧订阅。
- 调查无需后续反馈且队列已空时可关闭。关闭后保留历史，新的独立工作另用 investigation。研究方向和结束时机由主 Agent 判断。

~~~json
{"action":"close","to":"0123456789ab","message":"这条假设的区分实验已经完成，结论已登记"}
~~~

## 手动开题与实测订阅

在首次任务中独立写一行 `启用 TrainingRSI 问题研究，单次后台委托超时 120 分钟。`。主 Agent 自主确定问题。不同方向可并行，同一方向沿用 investigation。主 Agent 统筹跨问题组合。默认 researcher 负责归因、设计、实现与复验校正，experiment 负责实验。以下引用均为示例，替换成实际返回值。

~~~json
{"action":"investigate","investigation":"delay","goal":"沿这次更新查明等待并研究可验证的干预，保留反例","sources":["profile/step@1"]}
~~~

Worker 写公开产物，按实际结果选择研究工具。可依次登记 point、candidate、prediction，也可只记录反例或补测请求。最后写好委托的输出文件，调用 report_result，结构如下。

~~~json
{"summary":"已交付实现，等待命中与实测","handoff":{"hypothesis":"上游发射过迟可能推迟首个消费者","uncertainty":"另一个分支可能覆盖收益","next_test":"同卡对照并检查目标分支","evidence_refs":["profile/step@1"],"outputs":["point/launch@1","candidate/local@1","prediction/local@1"],"watch":["candidate/local@1"]}}
~~~

- evidence_refs 仅接收 evidence、profile、measurement、settled、comparison 精确当前版本。evidence 仍是待核材料。outputs 只列本轮新写的公开记录，纯追问可传空列表。若误列自己较早委托的产物，系统核实同一会话和议题后将其归入 prior_outputs，仅作来源，不计新交付。统计和预测从对应版本读回，hypothesis 保持假设身份。报告可说明未知、反驳、暂缓或结束。
- 同一问题下有训练、采样和环境探针时，可选传 `"watch_purposes":["training","profile"]`，只让指定用途的后续结果触发本次订阅。值取自 submit 的 purpose，包括 training、profile、probe、microbenchmark、diagnostic。不传时所有用途都可触发。用途按提交声明核对，与是否成功、是否可计分无关。限定唤醒不会隐藏其他可读原件或改变已运行会话。需要精确到一个作业时订阅该 attempt 版本。
- diagnostic 全端正常退出后，主会话将诊断发现登记为 evidence，sources 同时直接引用同一作业的 attempt 和 settled，另可引用问题及优化点。首份匹配的 evidence 会连同回执交回仍有效的订阅。单独的成功回执不触发接续。研究者应独立复核诊断解释，诊断不参与训练计分。失败回执仍直接回传。
- 可订阅本次 outputs 或直接委托的 question、point、candidate、prediction、attempt。也可点名订阅委托后主 Agent 提交且直接引用委托问题或本次交付问题的 attempt，包括本人在同一委托内连续修订并逐版引用的中间问题版本。只接续指定作业，不扩展到同名作业或其他分支。实验委托不自动续派。已在 evidence_refs 或 outputs 中交回的结果视为本次已处理。测量须直接关联已绑定该版本的作业和终态。接续派回同一问题的原 Researcher 会话，用新目录和新权限。手动执行器需要主会话按原合同验收。出错或引用修订后，用准确新版本显式接续。
- 主 Agent 把使用的候选和事前预测交给有独占执行权的实验者，在 submit 中传 candidate、prediction 和 sources，或指定自己提交。不得把启用 watch 当作执行授权。无须等待的任务不填 watch。只有当前主循环收到证据才处理接续，结束会话不会留下外部调度器。
- 也可在 investigate 中用 after 引用上次回执，接续未关闭的研究线。新的判断、问题与产物用原编号修订。若组合引入新的待验证问题，可用新的 investigation 委托 researcher，在 sources 中引用各研究线的候选、预测和实测，保留原问题。

~~~json
{"action":"investigate","after":"worker/0123456789ab@3","goal":"核对上一版预测和反例，决定怎样继续","sources":["measurement/ref@1"]}
~~~

旧版已停用角色的公开回执仍可用 after 交给 researcher。原合同和作者不变，若无可用回执，显式指定 investigation 和已核验的 sources 重新委托。

用 research(handoff, after=...) 按委托展开，或传 investigation 查本问题的历史索引。用 research(get) 查精确版本。前任笔记、完整对话及设备权限不会随回执传递。revised_inputs 表示需复核，invalid_receipts 表示旧回执失效。自动验收检查委托、报告文件与交接格式，判断可信度仍需原件。research(workflow) 区分委托、引用、实际行动与返回。

## 用端点文件提交

本轮 JSON 文件最简结构为 `{"jobs":{"端点名":{"argv":["..."]}}}`，顶层还可放 id、owner、devices 和 purpose。已写入文件的字段无需在调用时重复传入。重复传入时值必须完全一致，包括 devices 顺序。核对 rank 到设备的映射、端点和命令后计算文件原始字节的 SHA-256。其他研究参数单独传入。

~~~json
{"action":"submit","job_file":"plans/run/submit.json","job_sha256":"替换为实际文件摘要","sources":["worker/0123456789ab@3","candidate/test@1"]}
~~~

端点命令仍经过原生检查。文件版本不匹配、越出工作区、与显式参数冲突或包含额外字段时不提交。设备租约、工作量核对和采样隔离规则保持不变。

## 一次登记并提交候选

主 Agent 可在 experiment 的 submit 参数中加入下列字段。改动可用文本或对象描述，以下仅示意格式。峰值的来源名与设备标识要和实际观测对应。

~~~json
{"sources":["point/hypothesis@1"],"trial":{"changes":"本轮实现或配置的改动","forecast":{"window":[4,6],"metrics":{"mean_step_ms":{"lower":36,"upper":42},"peak_bytes":{"allocator":{"device-id":123456}}}}}
~~~

工具先写候选、再写预测、最后登记作业意图。任一环节失败全部回滚。实际启动后则保留意图与失败原件。提交结果返回 candidate 和 bound_predictions，measure(training) 回传可核对的残差。内联预测的 forecast_warnings 说明哪些值缺少核对条件，作业意图已登记，勿重复提交。单个显存数字或区间以 unmapped_peak_estimate 保留，不能当成有来源的逐卡预测。没有逐卡依据时可省略 peak_bytes，通过 sources 引用实际使用的模型版本和假设。复跑同一候选并沿用预测时，将内联提交回执的 submit_fields 展开为顶层 candidate 和 prediction，省略 trial。重新预测时用顶层 candidate 和 trial.forecast，去掉顶层和 sources 中的旧预测。sources 中的 prediction/ 会绑定预测，candidate/ 只引用候选。自由探索可显式用 trial="explore"，不会生成预测或候选。任何提交都不根据名称或命令推断研究路线。

已启用问题研究的任务书如单独写明“主 Agent 引用优化点或指定候选提交训练时，区分候选验证和自由探索。”，主 Agent 提交 training 时，如用 sources 直接引用 point 或用 candidate 选定候选，须选择以上一种表达。此条件不涉及未绑定候选或优化点的试跑、诊断、微基准或采样。

## 收到研究 Guard 提醒时

| 时点 | 核对方法 |
| --- | --- |
| 拿到实测或采样回执 | 查当前 investigation 和 watch，再决定是否派发或接续。单独核验采到哪些 rank、哪一步和哪些依赖。 |
| 提出问题、生成候选 | 用 measure(bounds) 明确条件和边界。用 measure(cost) 比较方案。传 id 登记可引用的计算，或在研究记录中用 cost_request。 |
| 提交试跑 | 直接关联订阅版本，核对本方案的步时、峰值和路径依据。只有间接引用时，订阅可能收不到结果。 |
| 非零退出后再试 | 先核实终态和首个失败阶段。若引用 OOM 作证，说明补偿在何时释放哪些对象、增加什么开销。只改启动参数也可能是有效诊断。 |
| Researcher 交接 | 希望接续时在 handoff.watch 写精确版本。若已结束，说明结束理由。 |

提交和交接的可覆盖提醒会先暂停这次调用。修改参数补证，或在原工具的顶层加 `_override_reason` 说明取舍再试。授权、互斥和数值校验仍按原规则执行。相同设备组与研究线的同类缺口确认后不重复打断。没有问题、调查编号或具名候选的内联短筛共享一次提醒。切换设备组、修订问题、引用新失败都可能重新触发。诊断和普通探索不要求完整方案，疑似重复提交仍需核实。

## 重复传输故障核查

问题研究任务可单独写一行 `同组不同作业重复报告相同传输调用错误时，自动委托只读核查。`。当前支持日志中明确的 ibv 调用失败。按完整设备集合、执行端、调用、接口、端口、状态与错误码匹配。仅比较当前进程收到且已核验的不同失败作业，重复行不增加次数。用 research(workflow) 查 repeated_call_errors。

首次重复时每组登记一次只读调查，实验 Worker 收到两份作业与回执引用，无用卡和重试权。主 Agent 决定是否继续、改变验证方法或暂缓。已有明确的同源实验委托时复用。相同错误不能证明同一根因，也不能据此永久排除某组。

仅旧版“自动分工”任务中，若核验过的训练作业已启动但所有端点的回传输出均无可识别进度或常见报错，首次发现时委托实验 Worker 只读核查输出链路。此项核查与训练更新归因相互独立，未执行进程或回执无法验证时不触发。原件缺失不能用手工重写账本填补。

## 同组初筛复核

已启用问题研究与同组初筛的任务书可另起一行写明“同组初筛与正式配对要求双方都声明完整的模型初态覆盖。”。这个选项要求初筛各方与正式配对引用的数值参考都提供 full_declared。对照条件、采集范围是否属实仍需核查。只有初态 ID、抽样或不完整的记录可继续用于诊断，使用 diagnostic_only 查询配对差值。

问题研究开启后，主 Agent 提交时的 entry_change 只反映同一设备集合前后两次训练 argv 中绝对脚本路径的参数位置或参数数量变化。没有此项也不能推断脚本内容不变。wait 的 identity_records 是逐端标记计数，reported_collection_errors 标出日志行首的采集报错。正式证据仍以 measure 从原件核验的结果为准。

开启问题研究的任务书可在正文单独写一行，按任务修改数字。该行要出现在首次用户任务中，不能置于代码块或重复出现。

~~~text
启用同组初筛复核，计时第 4 至 6 步，逐步损失绝对容差 0.001、相对容差 0.001。
~~~

复核只读当前原生测量，按提交声明的设备集合分组。同一次启动登记多个窗口只算一次。独立测量中优先采用工作量字段齐全、没有明确部分初态覆盖的记录作计算参照，再按覆盖步数从长到短、提交先后确定方向。只有不完整记录时仍列出证据缺口。对其他作业各自核对真实终态、全长、共同前缀逐步误差和指定计时窗口，不截短较长的被比较作业。参照方向与性能排序无关，主 Agent 仍可用 measure(verify) 明确指定其他对照。未指定该行时不会推定窗口与容差。

新结果会交给主 Agent 和当前复核器，research(workflow) 与报告从原件重新核验。one_run_only 表示当前组只有一个可查作业，no_independent_reference 表示没有可用的独立参照。mismatch 表示存在不相符字段或超差步，incomplete 表示证据不完整，unverified 表示无法复算。recorded_fields_match 只证明已记录的字段相符。一个合格布局即可起步，核实设备、实现和初态覆盖。改选时新建基线版本，保留旧版配对。未关联预测的试跑不能事后补记为事前预测。

启用同组复核后，主 Agent 在当前进程显式执行的 measure(verify) 共同窗口查询也会在发布报告时由原件复算。按指定的 reference、observed、窗口及容差去重。程序将最大误差和出现的步号写入 measurements.md，所有数值判断均包括共同前缀的预热步。文字交付引用该表，勿用抽取的几步估算误差。查询本身不写账本。报告保存查询条件，后续只继续复算仍为当前版本的两份测量。未发布前若进程重启，需要重新查询。仅有诊断不能声称正式配对。

## 让下一次作业自动回读一个观测

仅适用于任务书开启问题研究的会话。主 Agent 或 Worker 在撰写 question、point 或 evidence 时，可一次附上要读取的原始观测。这里的 `after` 是同卡组的既有作业，须同时列入 sources。无需为回读单独提交训练。

~~~json
{"action":"question","id":"launch","sources":["attempt/a@1"],"data":{"question":"同组重试是否还出现这段等待？","observe_next":{"after":"attempt/a@1","endpoint":"node0","iteration":4,"timer":"backward-compute"}}}
~~~

一次请求选一种已有日志。

- `timer` 精确匹配 Megatron 计时表项，跨 rank 极值无法确定最慢 rank 或关键路径。
- 换为 `"printed":"step_ms"` 查 Megatron 迭代行。同样支持 consumed、samples、loss、grad_norm、skips 和 nan。打印标签可能对应区间。核对跳步、计时重置与日志粒度。
- 换为 `"memory_tag":"post_forward","rank":3` 查 TRAINING_RSI_MEM 中 step、rank 与 tag 均相同的记录。rank 来自日志自报，字节计数按原字段返回。

按提交顺序查看来源之后首个同设备集合的原生 training 作业。已在请求前终结的作业跳过，在跑的作业可以接续。到达终态后核验指定端点的回执、命令和输出摘要。回读不修改训练入口，不采样、不占卡、不增加跑次。用 `research(action="workflow")` 查 pending_readbacks 与 readbacks。结果沿用精确引用，observed、uncovered、ambiguous、unverified 分别代表原件可读、未覆盖、不能唯一确定、无法核验。失败作业也可有打印值。均仅作诊断，不能证明工作量、初态、版本可比或建议已采纳。submitted_before_request 表示提交早于请求。

修订请求时写新版本，省略 observe_next 即停用旧请求。主 Agent 亦可在 question 或 evidence 的 data.cancel_readback 中填请求记录的版本引用，同时在 sources 引用它。历史结果不删除。

## 查询可复用的脚本

~~~json
{"action":"helpers","module":"batch_identity"}
{"action":"helpers","module":"measurement/batch_identity.py"}
~~~

速查表中的模块名可以直接传给 research 的 helpers。两个示例查询同一模块，任选一个即可。同名时按提示指定相对路径。结果含规范的 module 路径、绝对路径、文件摘要、公开接口和说明。只读已安装的脚本，无须先列目录、创建实验或执行脚本。按返回行号查看源码。需要完整清单时省略 module。

一次速查多个模块时改用 `{"action":"helpers","modules":["batch_identity","parameter_identity","observations"]}`，返回简短用法或公开接口签名。需要直接使用原件时可跳过查询，调用 research 的 stage，回执中的 quick_start 包含可用的接入示例。modules 同样接受模块名或相对路径。示例中的父目录须已存在，并在本轮工作区内。Worker 还须有该目录的委托写权限。

~~~json
{"action":"stage","directory":"search/impl","modules":["batch_identity","observations"]}
~~~

返回 directory、各原件的文件名、字节数与 SHA256，以及可直接传给 experiment 的 artifacts 列表。相同父目录、相同模块及版本复用同一份内容。若原件被改写则报错，保留现场。暂存只在本地写入，不会执行模块或远程传输。

远端未安装 Skill 时，随本轮授权材料送出选定的原文件。保持文件名，将其所在的专用目录加入本轮进程的模块搜索路径，按 standalone_import 导入。远端核对实际加载的文件路径与 SHA256。提交时可用 artifacts 登记本轮本地副本。查询本身不会上传文件、导入待查模块或授予写权限。若任务要求的切分或采样语义不同，按需扩展，并记录与原模块的差异和测试。

临时文件也受本轮写入范围限制。一次性脚本可直接从标准输入执行。连续命令有依赖时用 && 或逐项检查退出状态，分别保留失败步骤和输出。不要用最后一项的退出码推断所有操作成功。

## 检查 Python 实现

使用 measure 检查本轮工作区内的源码，不执行文件。可在构建前后对同一组名称复查。

~~~json
{"action":"implementation","input":"search/impl/entry.py","symbols":["hook","step"]}
~~~

输出文件摘要、定义行、重复定义及可能的调用位置。需要验证实际绑定和进入情况时，按[独立工具用法](tools.md)调用 implementation_identity.py 的 observe，分别保留各端证据。

## 共享状态 research

主会话提交实验、入账测量或记录证据时，`routed_investigations` 显示本次实际收到记录的调查，`linked_sources` 列出关联版本。路由不表示已读或已采纳。需要补关联时，可另写一条 evidence，在 sources 里同时引用原始记录和相应问题的精确版本。保留原提交与当时依据。

主会话在 `shell_jobs.wait` 或 `wait_any` 等待后台作业时，新的实验终态、Worker 报告或外部证据也可能唤醒等待。返回的版本号指向本次通知，后台命令和未读输出保留。原作业结果仍用同一个 job_id 查询，勿重复提交。REPORTED 表示已交回材料，验收情况另查。

~~~json
{"action":"board"}
{"action":"completed"}
{"action":"checkpoint","summary":"入口核对过程见 search/entry.md。还需确认更新成功信号由哪个进程记录。","sources":["evidence/entry@1"]}
{"action":"checkpoint","summary":"需核对当前对照的重算方式。","run_claims":[{"attempt":"ref","measurement":"measurement/ref@1","total":10,"window":[6,10],"exit_codes":{"n0":0},"note":"核对实际入口"}],"sources":["measurement/ref@1"]}
{"action":"record","kind":"baseline","id":"A","data":{"summary":"冻结版本及依据"},"sources":["measurement/ref@1"]}
{"action":"record","kind":"evidence","id":"gap","data":{"summary":"观察到消费流等待，需核实前驱","report":"search/trace.md"}}
{"action":"point","id":"P","data":{"title":"定位消费等待","baseline":"baseline/A@1","level":"model","evidence":["measurement/ref@1","evidence/gap@1"],"status":"investigating"}}
{"action":"candidate","id":"C","data":{"title":"修改发射时机","points":["point/P@1"],"changes":[{"patch":"changes.diff"}],"priority":"先验证依赖","status":"ready"}}
{"action":"record","kind":"prediction","id":"F","data":{"candidate":"candidate/C@1","window":[4,6],"metric":"step","unit":"ms","value":120,"metrics":{"mean_step_ms":120,"peak_bytes":{"allocator":{"device-id":123456}}}}}
{"action":"related","ref":"candidate/C@1"}
{"action":"get","ref":"point/P"}
{"action":"get","ref":"attempt/run-id@1"}
{"action":"history","ref":"point/P"}
~~~

completed 只从本轮当前调查可见的记录中，列出所有预期执行端均有零退出回执的作业，包括诊断作业。记录窗口来自当前测量，log_endpoint 是日志打印端。核对 changed_sources，再按需复算。未记录的计时项或 rank 覆盖保留未知。direct_refs 和 delegated_roles 只列直接引用这些版本的调查材料和委托，间接引用、实际阅读和因果验证需另查。sources 可用于交接。

明确读取本轮当前的原生提交或终态时，`run_facts` 先核验本地回执、命令参数与日志摘要。它按实际提交关联当前调查下的测量，包括另取名字的窗口，复算成功才显示该版指标和比较范围。某项 `unverified` 时查明原因，原始记录仍可查阅。只需读账本时加 `ledger_only=true`。这个查询不会启动远端命令，也不会修改账本。

用 `run_facts` 的 `read_only_query` 追查异常栈与逐卡记录，计时表可从相应执行端的 `read_only_queries.timers` 加上自选 window 查阅。实现标记是进程自报，不能证明每份补丁均已加载。一条失败回执只描述该次执行，静态显存估算的偏差、分配时机与实际路由仍需分别验证。

两个候选使用同一数值参考和计时窗口时，可调用 `research(action="compare", observed="measurement/trial@1", reference="measurement/control@1")`。`matched_peak_deltas` 先按来源和设备标识配对，再统计差值区间与均值。用 `reported_peak_changes` 查具体设备与缺失项。峰值覆盖各自记录的全部上报范围，核实重置时机和参与角色后再做归因。

checkpoint 按当前调用者保存一份可修订的交接。只写核实过的路径、证据和待解问题。动态租约、作业状态和正式数字由对应工具查询。sources 用当前调查可见的最新版本。再次调用会更新本人交接，也可传 expected 指定旧版本。恢复、evict 或 hard_reset 后会收到交接及 Worker 输出位置。引用已变时，changed_sources 给出版本变化，旧笔记只留在历史。get 用 checkpoint/main 或 checkpoint/委托编号按需查阅，不能用笔记代替原件。

逐次运行的说明放在 run_claims，用 attempt 指定作业编号。可附 submitted、exit_codes、total、window 和 measurement。measurement 只填已有的完整版本，如 `measurement/control@1`。没有测量时省略该字段，填写 null 会报错。仅填 attempt 可查看可见记录。run_checks 把显式字段与可见账本对照，conflicts 和 unverified 分开列出。只核对声明全长与计时窗口，无法从中推断已成功更新的步数。工具不解析自由文本，不重写笔记。动态复核结果不取代 sources 的正式引用。恢复时按当前可见版本重新计算。

交接出现版本冲突时，保留返回的有效引用。核对变更后修订笔记，再重试提交。若要解释两版差异，先写一条同时引用两版的 evidence，在交接中引用这条比较记录和仍有效的来源。旧的文件摘要不能直接改挂在新版本上。

驱逐后的精简快照保留 terminal_receipts，按终态版本列出逐端退出码。unsettled 列的是尚无终态回执的提交。交接里的 agent_note 是写入者的笔记，可能在终态之后仍称作业运行中。遇到冲突时用 experiment 的 status 核对提交和回执，再修订笔记。退出码 0 也不能代替更新与数值验收。

若交接后出现新的测量、配对、预测、审阅、证据或报告，`since_checkpoint` 列出本人交接版本和之后仍有效的版本引用。即便上一次模型响应已确认收到，驱逐恢复时仍会带回这些摘要。它说明写入先后，不能证明某条记录已经复核。用 get 查原文、verify 重核测量，交接更新后按新版本继续。

委托引用的来源修订后，`delegation_source_changes` 在增量和恢复快照中列出委托编号以及新旧版本。主 Agent 可核查各委托，Worker 查看自己的委托。原授权和提交版本保持不变。收到带 `truncated` 的摘要时，用其中的 `read_only_query` 读取原文再判断影响。看板中的 delegation、review、point 和 candidate 可沿 `upstream_changes` 查受影响的依据。记录引用自身的历史版本时显示 `prior_versions`，保留修订沿革。

checkpoint 可附 artifacts 数组。每项含 path、sha256、ref 和可选的 endpoint。sha256 填现场采集的 64 位十六进制摘要，ref 填该次证据的精确版本，自动加入 sources。恢复时 agent_artifacts 只表示上次记录，工具不会访问这些路径或自动授权执行。重建、更新源码或切换端点后重新核对。证据版本变化时只提示 changed_sources，不再传递旧摘要。

point 和 candidate 的 data.title 或 data.summary 描述待验证的问题或方案。data.evidence 放证据的精确版本引用，顶层 sources 可同时关联其他来源。日志路径、文字和现象先存入 kind 为 evidence 的记录，取实际返回的 ref。没有观测时可先记录假设，留空证据列表。candidate 需要非空 changes，可表达任意实现。baseline、parent、points、dependencies、conflicts、evidence 使用精确版本。补充文本、假设、范围、待验证项等可加任意字段。sources 也可直接传入版本数组。提交新版本传 expected 和完整 data。查看历史版本时 current 指向最新版本。旧的预测仍然按原始提交绑定，不会被修正后的估计覆盖。

prediction 允许保留文字、范围及假设。若需按实测计算残差，按真实候选版本分别记录 data.candidate、data.window 和 data.metrics。在 metrics 中按同一口径写 mean_step_ms 或 peak_bytes，后者按测量来源和设备标识分组，单位为字节。每个量可填一个数，或填带 lower 和 upper 的数值区间。保留估计的来源和作用域。候选的预测入账后，返回可用于提交的 submit_fields。核对内容、窗口、单位和设备，按需修订。提交时传入其中的 candidate 和 prediction 两个字段，在回执与看板的 bound_predictions 核对绑定。只写 candidate 不会代选或自动绑定预测。若已提交，不可把事后补写的预测充当前置预测。

若假设是某个来源的逐设备总峰值相对实测值发生明确变化，可在 record 顶层或 data 内指定一次 peak_projection。确认返回 peak_projection.predicted 已按设备展开，原始自由文本不能自动成为逐卡预测。以下示例假定所有观测到的参与设备都减少 1 至 2 MiB。工具先从原件复核引用的当前测量，再将有符号的变化量逐卡相加，写入本次预测的 data.metrics.peak_bytes。保留 data.peak_basis 和源版本。不能同时提供已有的 peak_bytes。

~~~json
{"action":"record","kind":"prediction","id":"p","data":{"candidate":"candidate/C@1","window":[4,6],"metrics":{"mean_step_ms":{"lower":48,"upper":52}}},"peak_projection":{"reference":"measurement/ref@1","source":"allocator","all_observed_delta_bytes":{"lower":-2097152,"upper":-1048576}}}
~~~

只预测部分设备，或各卡变化不同，可将 all_observed_delta_bytes 换成 `"by_device_delta_bytes":{"device-0":-2048,"device-1":{"lower":0,"upper":1024}}`。只引用该来源实际采到的参与设备，核查 missing_observations、without_delta 和 outside_participants。步时窗口须一致，另行确认峰值重置区间、阶段、设备分工和对象存活范围。布局映射变化、峰值迁移或仅知道局部临时量的变化时，先按实际生命周期建模。若没有足够的证据，保留文字假设和缺口。

board 展示当前调查的结构化对象，含 worker 交付位置和 evidence 引用。假设可独立记录，有证据后将实际参考的版本补回原优化点。older_inputs 表示直接引用了旧版本。upstream_changes 沿依赖传播新旧版本映射，供 Agent 判断哪些解释需要重新核实，历史试验的实际输入保持不变。一个试验有多组窗口时，按实际 attempt 查看 measurements 清单。主 Agent 可查全局。归因和设计可维护 point，设计可维护 candidate，实验者用 evidence 反馈。同一问题在委托和实验传相同 investigation，交接引用 sources。诊断、初筛和独立取证无需虚构候选或优化点。

### 持续调查与接手

`research(action="question")` 是 `record(kind="question")` 的简写。每条记录可用自由文本写问题、竞争解释、下一项判别观测、当前判断与重开条件。status 由记录者给出，可以省略或自行命名。首次写入时，主 Agent 的 investigation 默认同 id，也可以指定已有调查编号。Worker 的记录沿用本次调查。修订保持原调查，expected 填上次版本号。省略 data.question 会沿用上一版的文字题面，可以改写或显式传 null 清除。其他字段和 sources 按本版完整提交，旧判断不会自动带入。不同问题可以相互引用。

以下是示例，不指定研究方向。编号、观察与来源按实际账本替换。

~~~json
{"action":"question","id":"delay","investigation":"timing","sources":["measurement/run@1","evidence/timers@1"],"data":{"question":"哪段工作推迟了这次更新？","alternatives":["输入到达晚","通信完成后主机才发射消费者"],"status":"缺少时序证据","next_test":"对齐同一步的输入就绪、通信完成和首次消费"}}
{"action":"handoff","investigation":"timing"}
{"action":"question","id":"delay","expected":1,"sources":["point/batch@1","evidence/timers@2","measurement/run@1"],"data":{"question":"哪段工作推迟了这次更新？","status":"继续调查","judgment":"保留容量对照，暂不估计它能减少的等待","reason":"修订后计时表无法确定最晚到达者","revisit":"获得对应通信组与首次消费者的同一步事件"}}
~~~

- 新委托在原生 constraints 中填 `"investigation":"timing","sources":["question/delay@2","measurement/run@1","evidence/timers@2"]`。goal 描述本次需回答的问题，授权按本次任务单列。已完成委托由同一调查下的新合同接续，不重用旧权限。完成和已读均不代替实测或复核。
- 查看当前问题用 questions。它也显示其他记录中明写的 question、gaps 和 unverified。作业提交时可传 question 和 gaps，保留本次检验范围。未写状态时不从正文猜测。按 get 或 history 查询确切版本和沿革。
- delegated_to 列出直接引用该问题版本的委托。shared_input_delegations 只表示两者引用了相同版本的来源，具体交集见 questions 的 shared_inputs。共引不能证明 Worker 收到该问题。需要接续时，在新委托的 constraints.sources 里明确给出问题版本。
- research_context 的 topics 显示问题和本次新增缺口。revised_inputs 用旧版本作键，current 是当前证据，cited_by 列出直接引用旧版的对象。joint_judgments 指明哪些带 judgment 的记录同时引用受影响对象和新证据，不能据此推断已解决。间接影响查看 board 的 upstream_changes。恢复上下文会重新构建索引。
- handoff 是只读查询。主 Agent 传 investigation，Worker 可省略且只能查本次调查。contracts 按委托列出来源、版本变化、角色、当前状态、可用产物位置及明确关联的贡献。since_worker_record 只按最近 Worker 状态记录之后的写入时间列出可见版本。Worker 初始化时先给出数量，按需查询明细。共享判断另写 evidence 并关联问题版本，个人 checkpoint 不作为接手材料。引用路径不授予读写权限。
- Worker 通过 report_result 提交的摘要在主 Agent 观察到相应回执后记为 self_report。交接快照通过 self_report_query 指向该版原文。历史回执可能只有产物路径。摘要代表 Worker 自述，验收仍查原件。回收时即使已收到过修订，也会沿这份委托的引用再展示相关变化。


预测写入时，`warnings` 提示无法直接计算残差的字段。检查窗口是否恰好覆盖拟计时的更新，区间用数值上下界表示。无法按设备估算的总量可保留文字说明，不要复制到每张卡。记录峰值的采集点和最近一次重置范围，作业退出时上报的分配器峰值可能覆盖预热，不能仅凭计时窗口判定其归属。

登记候选或带候选的预测后，用返回的 `submit_fields` 填充下一次 `experiment.submit` 的对应参数。用 `research.get` 读同一版本的 `submission_bindings` 核对提交时的关联。列出的 `matches_submit_fields` 只核候选与预测版本，不能证明实现生效。较早的提交不会因新登记自动关联。作业说明 `question` 是自由文本，传递共享问题用 `sources`。

训练测量和只读复核返回的 `bound_forecasts` 按提交时关联的预测版本列出窗口、可匹配指标、残差、排除项和缺失原因。若有匹配项，可按返回的 `query` 单独调用 measure.residual。匹配只核对字段与数值口径，峰值的实测覆盖范围仍要查采集端。事后修订保留独立版本和理由，原提交的绑定保持不变。

## 共享源码快照

首位获准读源码的角色按实际路径批量取文件。内置 `resources/source_inventory.py` 可单独从标准输入读取同一份路径映射。传给 `experiment` 的 `transport` 必须在目标环境启动接收标准输入的 Python。只读取逐个给出的绝对 Python 文件路径，拒绝链接和目录遍历，不执行或导入源码。使用本次委托允许写入的现有目录，工具在其中创建新的私有目录。

```json
{"action":"source","id":"entry-src","transport":["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","node-a","docker","exec","-i","authorized","python3","-I","-B","-"],"directory":"search/inspect","python_files":{"entry":"/app/train.py","args":"/app/arguments.py"},"symbols":["train_step","--batch-size"]}
```

`ref` 指向本轮共享证据。核对 available、unresolved、文件名和摘要。符号匹配结果为 [别名, 类型, 起始行, 末行]，只支持静态定义、类型注解和字面量 add_argument 选项。动态声明、条件分支和实际生效配置仍需单独核对。缺文件或语法版本不兼容会保留其余文件，按需补查缺口。主 Agent 和其他 Worker 直接使用版本查询，校验原索引与本地副本，无需重连。源码片段和运行时命中可继续用 measure 的 implementation 等工具核对。

```json
{"action":"source","ref":"evidence/entry-src@1","symbols":["train_step","--batch-size"]}
```

## 资源与作业 experiment

probe 默认读取本机，远端需显式传 transport。id 是记录编号，不会决定连接目标。要等待进程或设备变化时，给 probe 传 `"watch":{"samples":6,"interval":15}` 和 `"options":["--nvidia"]`。采样次数和间隔秒数按任务选择，不同时传 --samples 和 --interval。可以同时观察指定容器。以宿主机身份、设备 UUID 和进程与设备的对应关系为准，容器视角单列。

容器探测的 summary 中，memory_used_mib 按完整 UUID 并排列出探测端与容器内的显存用量。两端有采样时间差，缺失值为 null，不能当作零。

watch.event 的 changed 只表示状态变化。作业更换、进程退出或设备集合变化都可能触发。unchanged 表示采样期间未观察到变化。采集缺失为 unknown，中断为 interrupted。连接失败返回工具错误。任何一种状态本身都不代表可提交。按任务核实全量设备、采样、租约和授权。summary 返回首末样本和实际次数，提供 id 后可按版本 inspect 完整观察。

~~~json
{"action":"probe","id":"node-a","view":"summary","transport":["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ControlPath=none","node-a","python3","-B","-"],"options":["--nvidia","--extended","--nvlink","--rdma","--container","authorized","--inside","--samples","2","--interval","5"]}
{"action":"inspect","ref":"probe/node-a@1"}
{"action":"inspect","refs":["probe/node-a@1","probe/node-b@1"]}
{"action":"inspect","ref":"probe/node-a@1","path":["samples",0,"container","stdout"]}
{"action":"show"}
{"action":"show","owner":"ticket","devices":["device-id"]}
{"action":"acquire","owner":"ticket","devices":["device-id"]}
{"action":"submit","id":"trial","purpose":"training","candidate":"candidate/C@1","prediction":"prediction/F@1","owner":"ticket","devices":["device-id"],"artifacts":["changes.diff"],"jobs":{"node-a":{"transport":["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ControlPath=none","node-a","docker","exec","-i","authorized","python3","-B","-"],"expected_host":"container-hostname-a","directory":"/authorized/current/trial-a","argv":["bash","/authorized/current/train.sh"]}}}
{"action":"wait","id":"trial"}
{"action":"status","id":"trial"}
{"action":"identity","id":"trial","endpoint":"node-a"}
{"action":"release","owner":"ticket","devices":["device-id"]}
~~~

- probe 指定 view 为 summary 可分别查看各次采样的执行端、容器、设备 UUID 差异、计算进程和错误。sampled_at 按查看端时区显示采样时间，sampled_ns 保留原始时钟。记录时间引用实测字段，不能从记录名推算。probe_endpoint 指探针实际运行处。要观察宿主机，请直接在宿主机运行探针，传 --container 和 --inside 另取容器视角。进程列表为空只表示该视角未观测到进程，null 表示没有可靠结果。由 Agent 结合授权、时刻、占用与设备对应关系判断。
- 有 id 的探查保留原件。inspect 用精确版本离线查询，view 为 raw 读完整记录，path 从 facts 开始逐层取原始字段。仅采样一次时省掉 samples 及序号。再次确认现场需要新采样。
- inspect 的 refs 按给定版本对照多机多次观察，相同引用只列一次。按 uuids 表对齐设备，记录中的本地序号可能变化。processes 为 null 时观测不完整，空数组仅说明该次未观测到进程。用每行 ref 和 path 回查对应样本。不要把跨机本地时间视为已对齐。
- probe 在明确指定的通道执行 probe_devices.py。传 id 时把完整证据存为 probe/id@版本，避免复制设备清单。主 Agent 在恢复、遗忘编号或遇到冲突时，先单独用 show 找回本轮目录持有的租约。research 的 status 和恢复快照也包含 leases。空列表表示本轮未持有本地租约，查询失败时是 null 并附 lease_error。两者都不能证明设备空闲。不要直接读共享锁库。
- 指定 owner 和 devices 时，show 返回每个设备的状态。free 表示没有本地锁，owned 表示与给定编号匹配。主 Agent 还可见 same_workspace_other_owner，表示本轮其他编号持有，用无参数 show 找回原编号。其他占用统一为 busy。acquire 和 release 用相同 owner 及完整物理设备标识数组。锁目录由运行时绑定，不传 directory 或 id。提交前核对租约、真实占用和实验回执，确认全部作业终止后再释放。Worker 提交必须匹配委托授权。设备锁仅协调同一控制机和用户。
- SSH 连接可用 ControlPath=none 禁用套接字复用。如果复用，按本轮目录和目标分别建连接。多个目标经同一跳板时，%h 可能相同。用独立通道核对每端主机名和设备标识，连接慢时可显式设 ConnectTimeout 和 ServerAliveInterval。
- 每端可传 expected_host，值取自执行 Python 的环境。容器内运行时用 probe 的 inside.hostname.stdout 去掉末尾换行，或通过容器内的 Python 单独探查。提交前并行核对所有指定端，任一不符则本次不提交。启动时再次核对，作业终态也检查回执。主机名可重复，另核对设备 UUID。此选项需要可重复调用的 Python stdin 通道。
- jobs 的键是参与端标识。多节点在同一次提交中给每一端独立的 argv、通道和专属新回执目录，所有前台命令并发启动。目录的父目录须已经存在。无 transport 的命令在本地工作区执行，自动分配回执目录。禁止在参数中存放密钥。artifacts 是本地实际提交材料的路径，用于计算摘要。传实际脚本、配置、补丁等，仍需核实远端加载。训练用 training，非计分取证可传 profile、microbenchmark、probe 或 diagnostic。
- 将远程和容器通道放进 transport，让回执包装器和实际前台作业在同一执行环境内。若 argv 是 ssh、docker exec 等客户端，stop 无法确认会停止服务端工作，识别到直接客户端时会拒绝停止。脚本中转的调用仍需自行核实。保留原始标准输出和错误流，不能只在端内重定向。若额外使用管道保存副本，保留训练命令真实退出码。
- transport 是执行 Python stdin 的完整 argv，末项为 -。实际训练命令置于 argv，须等待所有本次进程，不能后台化。资源工具 command_receipt.py 在执行端记录直接子进程。命令行、目录、日志属于实验材料。训练端输出自动回传，核实身份及摘要后在本地 search/runs/编号/参与端 下发布 output.log 和 exit.json，并自动登记 settled。启动过程的本地异常看 search/observers/编号.log。
- 绑定 expected_host 时，提交前在同一次请求内核实回执目录的直接父目录已存在、目标路径未占用。父目录要在启动前准备好，训练脚本执行时才建就晚了。若随后创建目录失败，检查回执的 failure_stage、errno 和 child_spawned。receipt_directory 与 spawn 对应包装器在子进程启动前的失败，退出码不能解释为训练退出码。
- 单端失联时，主 Agent 或原提交 Worker 用 identity 传作业 id 和登记的 endpoint。工具仅按提交时的通道查执行端回执目录和直接子进程身份。identity_match 只说明当时身份匹配，exit_recorded 仍需回收原件，unknown 不证明进程退出。无需遍历进程表或读取命令行。执行端身份与宿主机占卡 PID 可能属于不同命名空间。
- 获准停止本轮作业时，先核对原始身份、占用与停止条件。由主 Agent 对每个需要停止的端点调用 `experiment(action="stop", id="trial", endpoint="node-a")`。只接收已提交的作业编号和执行端，不接收 PID 或信号参数。需要本轮仍持有完整租约，远端需在提交时绑定 expected_host。仅适用于带独立子进程组的新原生包装器。停止请求会在原回执目录留一个与该次启动绑定的标记。原包装器检查直属子进程仍由其持有、组与会话隔离后只发送一次 TERM。不会强杀或自动重试。若进程不响应，保留未决状态并报告。不能按同组 PID 自行发送信号，也不能通过脚本改写被阻止的操作。
- requested 只说明请求标记存在，check_exit 提示已有端点记录。用 wait 或 collect 核对真实退出状态，逐端检查占卡与后代进程。直接子进程的退出不能证明脱离进程组的后代退出。若回执进程已消失且终态不可恢复，停止使用这组设备并保留锁，其他空闲组可继续原生提交。禁止另建后台驱动绕过未结算状态。
- SSH 断开只表示观察中断。先核查远端身份、终态、占卡与目录。原观察者退出后，主 Agent 可用 collect 加原 id 重取原端回执，不会重新启动。只复用已由观察者确认且摘要吻合的原件。手动核查结论用 research(record) 登记 evidence，不能补写 exit.json 或为原生作业手工登记 settled。证据不全则保留锁并报告阻塞。成功退出也需核实优化器更新。特殊后端见[自定义提交](state.md)。

### 把反例交接到原调查

主会话的 investigations 按调查编号列出历史委托、角色和状态。收到新失败回执时，linked_sources 列出该调查已关联的相关版本。它只表示来源已进入该调查的共享记录，不能据此推断有人复核过。失败作业自己的 investigation 可能与先前负责某项预测的调查不同。

核对实验的 handoff_sources，它列出提交、终态、提交时实际关联的候选与预测。按问题补入其他确切版本。若要继续原调查，可把这些版本放进新委托的 constraints.sources，沿用对应的 constraints.investigation。新委托必须明确本次授权，先前的提交权限不会跟随调查转移。只需把事实留给后续调查时，可用以下记录形式。数字、标识和文字按现场替换。

~~~json
{"action":"record","kind":"evidence","id":"allocation-check","investigation":"capacity","sources":["attempt/trial@1","settled/trial@1","candidate/C@1","prediction/F@1"],"data":{"attempt":"trial","summary":"分配警告与最终异常位置不同，单独核实各阶段是否成功，保留未能排除的解释。"}}
~~~

用 research 的 related 查询精确版本。delivery 的键是已关联的调查，值是该版摘要出现在增量消息 new 中且模型返回有效响应的会话标识。空数组表示没有该项确认。processed 只记录队列处理进度，包含被新版代替而跳过的旧版、其他角色的交接笔记。旧账本缺少摘要确认时保留未知。恢复快照、手工查询和间接引用不计入 delivery。复核是否完成要查接手者的实际产物。Worker 只查看自己的调查。

只有一份综合报告时，用 research 的 related 传 ref 和 upstream=true 可逐层回溯其真实引用，按版本去重。每项保留作者、来源和当前版本号。缺少的引用不会按文件名推断，修订后的版本不会代替原始提交。选择与本次调查有关的原件用 get 单独读取。

直接引用作业后，工具不会按名称匹配另一套预测。重算时查看原预测与当前修订的区别，给出哪些假设受到影响及后续验证依据。

### 失败取证

可单独向 [measurement/failure_evidence.py](../scripts/measurement/failure_evidence.py) 的 scan 传二进制日志流。该函数只扫描原文，不验证作业身份。

诊断中的 device_observations 按本次提交的设备核对覆盖范围。要把各端采样对到具体设备，可在训练进程完成全组身份检查后输出一行 `TRAINING_RSI_CHECK ` 加 JSON，含布尔值 ok、进程总数 world 和 participants 数组。每项给出全局 rank、local_rank、hostname、device。全局 rank 从 0 开始。每个设备对应一个 rank，主机名须与回执一致。映射缺失、冲突或与提交不符时只给 mapping_error，保留原始端点证据。工具无法单凭这些字段验证集合通信的计算结果。

sampled_devices 是有有效采样的设备数，devices_reporting_peak 是明确上报 peak 事件的设备数。diagnose 的 by_device 保留各卡身份、样本数、最大采样点 largest_sampled_allocation 及带来源的 reported_peaks。峰值归属取事件的 device，endpoint 只表示日志来源，同一个端点可以打印多个设备的峰值。缺项表示缺测。核对 rejected 及原日志的采集时刻、重置范围和失败位置。分配器读数不包括全部设备用量，部分步骤的峰值不能代表完整训练窗口。

即使当前未调用 wait，观察进程也会在首个端点非零退出且仍有其他端点等待回传时，尝试写入一次 `notice/<作业名>`。这是通知当时的状态。回读 `experiment(action="status", id=作业名)` 核对最新回执和待确认的端点。通知不触发终止、释放或重提，也不能证明其余端点仍在运行。

多端作业默认 wait 在首次核验到单端非零退出、其他端回执仍缺失时也会返回。此时 observation 为 partial_failure，newly_failed_endpoints 标明本次新发现的端点。**只有 settled 表示整组已有终态记录。** 同一工具实例再次等待不会被同一份回执反复唤醒。其他角色或恢复后的新进程仍可收到。只查现状用 status，endpoint_progress 区分已核验、缺失和无效回执。单端核对身份、提交命令、输出摘要和指定的主机名。缺少回执的执行端仍需核实，不能据此重提或释放设备。

主会话在默认 `experiment(wait)` 等待期间遇到新的传输告警时也可能提前返回，标记为 `observation=unverified_tail`。临时输出只提供排查线索，仍需查询状态。显式 `until_settled` 或 `until_any` 保留原等待条件。出现 `address_resolution` 时，可在各授权端核对实际发布的训练进程地址及容器内解析情况，不能只看首次 rendezvous 地址。对照后续进展区分地址族回退和持续阻塞。

需要等待任一指定端发布回执时传 `{"action":"wait","id":"trial","until_any":["node-a","node-b"]}`。只等待整组终态时传 `{"action":"wait","id":"trial","until_settled":true}`。两种选项互斥，均可设置 seconds（别名 timeout，二选一）。超时只结束本次等待，作业可能仍在运行。

原生作业非零退出时，wait 和 status 给出各端错误标记的行数和 diagnostic_query。新到达的失败回执也会自动核验并附上各端标记计数和只读查询。历史快照不重新扫描旧日志。reported_progress 给出该端最后打印的迭代头和结构化更新行。exception_sites 按异常帧列出显式 rank。发现分配器样本时，按探测点保留当前已分配量最大的一条现场、样本数和覆盖的 rank。first_adjacent_headers 仅记录首次可核对的相邻打印时间。按 read_only_queries 查询同一端的完整采样和间隔。先核对所有执行端，单端没有进度标记不能说明首步失败。末帧不唯一时分别核查。日志顺序无法证明所有 rank 同时完成，失败作业不能进入正式测量。出现 diagnostic_error 时保留原始终态，先核对证据。按需调用下列只读查询。

~~~json
{"action":"diagnose","id":"trial"}
{"action":"diagnose","id":"trial","view":"summary","markers":["MY_PATCH_PATH"]}
{"action":"diagnose","id":"retry","compare_id":"trial","view":"summary"}
{"action":"diagnose","id":"retry","compare_id":"trial"}
~~~

[measurement/megatron_memory.py](../scripts/measurement/megatron_memory.py) 的 reading 解析 Megatron 的 `[Rank …] (after … iterations) memory (MB)`，只描述打印时点。用 `diagnose(compare_id=…)` 看 `submission_delta.printed_memory_mb`。同组作业按端点、rank 和迭代标签配对，完全一致的重复行只计一次，冲突项不求差。详查 pairs 的行号与 max allocated 差值，单位沿用日志。先核实设备映射、重置时刻与覆盖范围。不要拿首步读数减去后续 OOM 时的已分配量来推算全程节省。

若日志含 ProcessGroupNCCL 的直接 watchdog 超时行，`collective_timeouts` 在每个执行端内按通信组、序号、操作和超时设置归集。reports 保留日志行号、日志前缀 rank、组内 rank、输入输出元素数和等待时长。可变分片的各参与者元素数可能不同。跨组的序号没有公共顺序。超时通知不证明通信本身是根因，需同其他端的异常和进度分别核对。

原生终态诊断的 `watchdog_coverage` 合并同一作业各端的直接上报。按 `counted_world_ranks` 统计有明确身份且无冲突的元素数，重复报告只计一次。已核实全局参与者时，`world_ranks_without_report` 列出没有直接上报的全局 rank。它们是否属于该通信组、是否参加了这次操作和实际载荷仍需其他证据。未给出最大值所在 rank 的计时表在 `maximizing_rank_by_timer` 保留空值。仅凭这些最大值无法核定可节省时间上界。

同一异常位置可能来自不同阶段。看 `exception_stacks` 中各 rank 实际打印的外层到内层调用和行号。完整诊断中的异常事件还保留 stack 逐帧的文件、源码行和日志行。仅看到末端 forward 不能区分首次前向和反向中的重计算。先核对外层调用、失败卡和最后一次确认的更新。截断的栈不补猜。

有可验证的参与者表时，`device_observations.exception_coverage` 按异常类别列出明确上报的 rank、没有上报的 rank 以及映射外的编号。只计算带 rank 前缀的异常，单独的分配器告警不会被计入对应异常。未上报不能证明成功。详查并指定 compare_id 时，`submission_delta.printed_loss_comparison` 保留两侧的日志行、上报端和 loss。仅在同一迭代两侧各有唯一打印值时，给出本次减去对照的差。失败前的日志可供诊断，不能证明已正确更新或数值等价。

若实现本身会打印 `[node0] MY_PATCH_PATH {"branch":"direct"}` 等事件，可在作业结束后用 markers 点名查询。逐端 marker_events 返回对应日志行号、原始前缀和 JSON 对象，格式异常标为 invalid。未出现标记时列表为空，不能推断未上报的 rank 走了哪个分支。提交附件只能说明提交了哪些文件。要验证补丁是否生效，结合运行时的加载路径、版本、分支标记和更新结果交叉核实。普通查询不会默认展开自定义标记。

也可在独立的 [measurement/marker_events.py](../scripts/measurement/marker_events.py) 中调用 `scan(stream, ["MY_PATCH_PATH"])`。传入二进制日志流和完整标记名。独立扫描只保留原文观测，作业回执和日志摘要由 diagnose 核验。

compare_id 对照两项提交，同时核对两次回执和各端上报的 implementation 摘要，无需先登记附件变更。缺少唯一摘要的端点标为未知，旧作业无法校验时保留 implementation_comparison_error。coverage_review 表示同路径提交文件变化但至少一个端点的实现摘要相同。可用 [manifest 和 observe](tools.md) 记录本轮实际加载的组件。

如需解释摘要差异，可额外打印 `RSI_IMPLEMENTATION ` 加单行 manifest JSON。每端仍须有唯一的 `TRAINING_RSI` implementation 标记。用 `experiment(action="diagnose", id=本次编号, compare_id=对照编号)` 查 `submission_delta.implementation_comparison`。manifest.verified 只表示各份清单按 files_sha256 和 settings 复算后与本端标记一致。reports 为两次端点上的清单数，无法据此判定 rank 覆盖。changed_count 统计增删改键，changed_keys 仅列简单标识符。正式配对仍核对完整摘要。运行目录等元数据单独记录，保留影响执行的配置，核查缓存状态和真实调用。

diagnose 校验本轮终态回执、提交命令和完整输出摘要，返回逐端日志相对路径与摘要。allocator_oom 单列分配器警告及对应 rank 和行号。分配器警告可能在后续重试前出现，不能单独证明作业因该分配退出。明细中的 device_index 是执行端局部设备号。明细保留逐端命令和回执摘要、原始时间戳、日志行号、显式 rank、相应异常的堆栈帧及日志中报告的显存数值和原单位。时间戳来自对应端，未校准端间时钟。verified 列出本次核验的摘要类型，submitted_artifacts 只取提交时的附件记录。summary 省去逐行事件。没有标识的 rank 为 null，空集合只说明没有匹配。行数可以包含重复报错，同一行可以出现多种标记。失败现场的显存读数与成功整步的峰值分开。工具不推断跨端时间顺序或因果关系，也不登记测量。

research 的 board 按提交时绑定的完整候选版本分组。artifact_variants 列出同一版本各次提交中摘要不同或缺失的附件，variant_paths 标记相关作业的差异路径。null 只表示该次未登记，不表示实际文件不存在。未看到差异也无法证明运行对象相同。用实际加载路径和调用证据复查。

指定 compare_id 后，若当前作业有设备观测，`submission_delta.reported_peak_comparison` 给出两次作业的逐端退出码、最后一条更新事件和配对数量。详查的 pairs 按设备标识和峰值来源并列唯一上报，保留两侧各自的 rank、字节数、日志端与行号。重复或单侧上报列在 unpaired。设备映射失败时报告对应侧的错误。失败前上报与成功全程峰值的覆盖范围不同。诊断工具不计算差值，可比测量的逐卡差值用 research.compare 核对。

提交差异摘要顺序为对照、当前。输出目录改变也会改变 argv，附件缺失记为 null。[megatron_arguments.py](../scripts/measurement/megatron_arguments.py) 读取日志中的 Megatron 参数表。对照时，`submission_delta.printed_arguments.endpoints` 按打印端列出变化字段及两侧原件行号，不回显参数值。两侧各有一张完整表才比较。重复或单侧字段见 unpaired_lines，无法识别的行见 unparsed_lines。打印值相同仍需核对实现加载和调用证据。参数或实现变化时，明确记录变动和对应候选版本，避免同名重试混入复测。

## 正式测量 measure

若任务要固定 Megatron 数值参数，在首条用户消息的 Markdown 表格中写一行 `| 计分必传参数 |`，第二列按 `参数名=数值` 分项加反引号，用顿号分隔。只接受 [megatron_arguments.py](../scripts/measurement/megatron_arguments.py) 中的计数和比率字段。该行在新账本创建时生效，主 Agent 和 Worker 共用，恢复时沿用原值。

对这类任务，`experiment(submit)` 在提交 training 前逐端检查显式参数，支持直接 argv 和常用 shell 的 `-c`、`-lc` 字面参数。把参数直接传给训练入口或由包装脚本透传，避免依赖变量展开或脚本内部默认值。静态检查无法证明脚本实际使用了参数。用 `measure(training)` 的 `megatron` 适配器复核原始日志，结果在 `evidence.scoring_arguments` 中保留要求、实际打印值和行号。允许计时端和参数打印端不同。任一参数表不完整、字段不唯一或值不同均不能计分。诊断和 Profile 保留独立用途，不能转为计分结果。

~~~json
{"action":"training","experiment":"ref","endpoint":"node-a","adapter":"megatron","total":10,"window":[6,10],"seq_length":2048}
{"action":"training","experiment":"trial","endpoint":"node-a","adapter":"megatron","total":6,"window":[4,6],"seq_length":2048,"reference":"measurement/ref@1","atol":0.001,"rtol":0.001}
{"action":"verify","observed":"measurement/trial@1"}
{"action":"verify","observed":"measurement/trial@1","window":[4,6]}
{"action":"verify","observed":"measurement/trial@1","reference":"measurement/ref@1","window":[4,6],"atol":0.001,"rtol":0.001}
{"action":"residual","forecast":"prediction/F@1","observed":"measurement/trial@1"}
{"action":"pairs","id":"ab","groups":[[["measurement/A1@1","A"],["measurement/B1@1","B"]],[["measurement/B2@1","B"],["measurement/A2@1","A"]]]}
{"action":"pairs","diagnostic_only":true,"groups":[[["measurement/A1@1","A"],["measurement/B1@1","B"]],[["measurement/B2@1","B"],["measurement/A2@1","A"]]]}
~~~

配对核验失败时，若能定位所有当前版本，错误中的 `pair_request_scope` 列出请求标签顺序、实际提交标签顺序、已记录的工作量缺项和失败步号。该次调用未登记比较。缺少关联或版本已变时，先核对精确版本。摘要不包含收益计算。

用 `{"action":"memory_samples","log":"search/trial.log"}` 或独立的 [measurement/memory_samples.py](../scripts/measurement/memory_samples.py) 核对单端显存采样。每个样本是一行 `TRAINING_RSI_MEM ` 加 JSON。必填 tag、全局 rank 和 allocated，可附 local_rank、step、call、reserved、max_allocated、max_reserved、device_free 和 device_total。所有容量字段使用实测字节。结果保留原数和换算后的 GiB，observed_ranks 只代表有样本的 rank。快照之间可能出现更高用量，不可用不同时间点的读数相减推断外部进程占用。未提供的字段留空。

多 rank 共用日志时，把前缀、JSON 和换行放在一次写入中。同一物理行内多个显存样本各有完整前缀和 JSON 时，按 line 与 ordinal 分开定位。任一段损坏或混入其他输出时整行记为无效。样本顺序不能代表不同设备上的执行先后。

执行端和设备映射核实后，diagnose 的 `device_observations.device_free_scope` 记录有整卡空闲量采样的设备数和最小采样点。逐卡查 `by_device` 下的 `least_sampled_device_free`。对照同一采样点的 allocated、reserved 与 device_free。分配器可复用的保留空间和设备全局空闲量口径不同，设备容量减去历史已分配峰值也无法确定新请求能否成功。

用 `{"action":"memory","input":"search/lifetimes.json"}` 核对估计的同时驻留量。单版可传生命周期数组。每条记录使用分片后的本地 shape，维度乘积乘以 itemsize（每元素字节数）得到稠密张量的字节数。含填充或共享底层存储时可直接提供实际 bytes，优先于形状推算。按字节数除以 2^30 得到 GiB，除以 10^9 得到 GB。

下面的权重和梯度各占 4 MiB，两个权重视图共用底层存储。同一 rank 在时刻 1 的峰值为 8,388,608 B，即 8 MiB。这里只计算列出的存储。

~~~json
[
  {"rank":0,"storage_id":"weight","start":0,"end":3,"shape":[1024,2048],"itemsize":2},
  {"rank":0,"storage_id":"weight","start":1,"end":2,"bytes":4194304},
  {"rank":0,"storage_id":"grad","start":1,"end":3,"shape":[1024,2048],"itemsize":2}
]
~~~

比较两版时，在 JSON 文件中分别写入两个完整数组和可选的逐卡容量。以下是说明错峰分配的简化样例，单位为字节。

~~~json
{
  "allocations": [
    {"rank":0,"storage_id":"early","start":0,"end":2,"bytes":200},
    {"rank":0,"storage_id":"late","start":2,"end":4,"bytes":150}
  ],
  "candidate": [
    {"rank":0,"storage_id":"early","start":0,"end":2,"bytes":200},
    {"rank":0,"storage_id":"late","start":2,"end":4,"bytes":50}
  ],
  "capacity":{"0":256}
}
~~~

两次峰值都是 200，delta_bytes 为 0。late 减少 100 字节时，early 所在的峰值没有变化。parent_breakdown 和 breakdown 分别列出首次达到峰值的时刻和当时存活的存储。按同一 rank 内的实际时间顺序给出左闭右开的区间，别名用相同的底层 storage_id。遗漏的常驻状态和分配器开销不会自动补齐，模型输出不能替代实际采样。

用 `{"action":"intervals","log":"search/trial.log"}` 可在失败的 Megatron 作业上查看同一端相邻日志行的时间差、报告的步时与累计步数。时间差受打印、同步和时钟影响，不能代替实际步时。某些实现首步单独打印后暂不重置，导致第二行记录两步均值。即使每步打印一次，仍需检查计时与损失的累计量分别何时清零。

遇到 `unknown observation type` 时，逐端查 `marker_counts`。它按类型显示标记数量和首次出现的行号，包含无法用于测量的自定义类型。只保留约定的测量事件使用 `TRAINING_RSI` 前缀。把 `registered_coverage` 等诊断清单单独保存，修正采集后重新实测，保留原日志。

无对照的训练测量遇到未知标记、重复或缺失实现摘要、计数越界时，工具会复核各端回执和日志，成功后附上 `marker_review`。同时查看各端标记数量、无效计数所在行、是否存在跨步损失且各端都没有独立的 `update_loss`。这份诊断不验证全部字段，也不修改测量结果。

用 `{"action":"timers","experiment":"trial","window":[4,6],"symbols":["forward-backward","backward-compute"]}` 逐端复核原生作业的回执、命令摘要和日志，读取 Megatron 紧跟迭代行的 `max time across ranks (ms)` 表。核对 all_logs_verified 与 unverified_endpoints。header_counts 为各端整份日志的表头数量，selected_table_counts 仅计关联到指定窗口的表。单独查一个文件时将 experiment 换成 log 传文件路径。query_scope 标明本次范围，空结果不能排除其他端有表。

省略 symbols 查看全部计时项，省略窗口只列原值。结果含原件摘要、行号、逐项覆盖次数及无法关联的表头行号。只有窗口内各步唯一、顺序连续、总步数一致且该项每步均有值时，才返回该项的打印最大值均值。核对计时器的重置范围，跨步累计值不可当作单步耗时。各项可能嵌套、重叠或取自不同 rank，不能求和当作整步，也不能单凭这些值断定关键路径。要验证暴露时间还需同一步的事件依赖或受控干预。

在实际打印分支读取重置前的两个分母。每个迭代只由一个记录端输出一次 `emit("log_span", iteration=i, time_steps=timed_iterations, loss_steps=advanced_iterations)`。逐步打印也可能跨步累计。分母未知时省略整组标记，不填 1。多报、漏报或在所选计时窗中出现累计计时会报错。窗外累计计时保留为原始观测。打印损失跨步时，须另有覆盖全部更新的独立全局 update_loss 才能比较。log_span=mixed 时在 aggregate_spans 中核对具体步次。禁止用均值差分还原 loss。

选择真实打印迭代的 endpoint。total 是本次声明的全长，window 是含首尾步的计时范围。短跑可比较更长独立数值参考的共同前缀，须完整验证两个运行。用同一次运行的不同窗口时另给 id。peak 是任务给出的同精度单卡峰值 TFLOP/s，仅存在实际单卡计算速率时填写。seq_length 仅能推算位置数。adapter 还支持 jsonl，每行一个迭代对象，含 iteration、loss、step_ms、samples、consumed、skipped，可带 tflops_per_gpu 及下列工作量字段。

### 训练侧观测

JSONL 的时间与损失跨度也单独发送 `log_span`，不要内嵌到迭代行。缺跨度时，即使提供了独立全局损失，计时仍只按打印值报告。Megatron 的同一迭代行应有唯一表头、打印流和步时，遇到混合记录保留原始日志，核对输出端后重新取证。

用 measure(intervals, log=日志路径) 查看 [interval_diagnostics.py](../scripts/measurement/interval_diagnostics.py) 返回的 hypotheses。对同一打印流中相邻的迭代，single_step_residual_ms 是本行打印值减去两行的时间差。若从第 1 步连续打印，prefix_mean_residual_ms 另假设每行都是从第 1 步开始的累计均值，计算相邻两行隐含的累计时间差，再减去打印间隔。两种残差只用于发现值得核查的累计和重置位置。打印时间包括日志延迟，不能据此反算单步性能或 loss。缺少连续前缀时查看 prefix_unavailable，无法核对的相邻行查看 unavailable。

正式 Megatron 测量识别行首形如 `[default7]:` 的打印流标签。log_span 要与对应迭代的执行端和打印流匹配，裸行单列。记录实际 time_steps、loss_steps，不能用打印频率代替分母。全局 update 可以来自汇总端，沿 update_sources 和 log_span_sources 核对原始行号。流标签不能用来推断全局 rank 或设备。解析器版本改变后要从原件复算并记录新版本，旧版结果保留原始指纹。

并行作业按实际提交的设备集合分组。compare 结果中的 device_scope 只核对声明的设备。跨组差值标记 diagnostic_only。control_matches_devices 标明数值参考是否也使用同一组。相同设备仍需另核对 rank 映射与实际占用。报告的 device_groups 分组列出作业和卡时，缺失端点时间时看 incomplete，不能用已知部分代替全量。

主进程的独立复核可见本进程最近核过的同版本 common_window 摘要。数值复算不改变对照绑定，也无法验证实现命中。要答复复核，在 research 的 record、question 或 finish 操作顶层同时传 review_ref 与 review_response。若仅记录其他实验事实，可省略这两个字段。

对已入账的测量，按看板上的 `read_only_query` 调用 verify。它从原件重算，不新建测量或修改原始对照。额外传入独立的数值参考、同一时间窗口和任务规定的公差时，`common_window` 分别核对两次真实作业的完整长度，比较覆盖 observed 全长的共同前缀，同时按指定窗口统计两边性能。两侧原有测量仍保持各自的窗口和对照。结果仅供诊断，不能代替训练对照入账。对于失败的作业，用 experiment.diagnose 详查各端的 `printed_iterations`，可以查看迭代打印行的行号、步时和 loss，缺测不补。不能用失败前的打印值代替完整作业。

仅加 window 时，`alternate_window` 保留原测量的对照、容差和全长，另算指定窗口。若需要长期保存第二个口径，用 training 传不同的 id。expected 会替换原 id 的当前版本，适用于纠正原记录。多窗口仍来自同一次提交，不能算作独立复跑。

两个作业的同窗核对还返回 `reported_peak_changes`，按来源和实际参与设备列出 observed 减 reference 的字节数。峰值标记来自整份日志，窗口只改变步时统计。分别核对峰值采样阶段、重置范围和设备角色。未匹配的来源和设备单列，缺测不按零计算。

读取 training、verify、preview、residual 和 research.board 的 `scope`，区分以下事实。

- `attempt` 为实跑身份，`total` 是作业全长，`window` 只指定性能窗口。同一作业的多个窗口不能互作复跑。
- `status=reference` 仅表示本次未传数值对照。看 `reference`、`compared_steps` 和 `failed_steps` 核实对照范围。不传对照时，空的失败列表不能用来证明等价。诊断时的 reference 是本地日志路径。
- `workload_complete` 描述所需字段是否齐全，`initial_id_compared` 说明是否比过初态标识。另查 `mismatched_fields` 及采集端实际覆盖的参数、样本和掩码。
- `printed_only` 为真时，当前或参考日志缺少单步计数，需核实累计量及重置位置。`mfu_source` 为 logged_tflops 时数字按日志速率折算。峰值未传入时不展示 MFU。

在实验设计阶段安排下列取证。可在训练端引入 `measurement/observations.py`，在计时外调用 `emit("update", **fields)` 等函数。每次调用将标记、JSON 对象和换行一起写入标准输出。两种适配器都读取以 `TRAINING_RSI ` 开头的观测，用来连接全局更新、显存峰值和实现证据。不得用虚构的摘要、预计值或启动参数代替观测。

多个进程写入同一日志时，若同一物理行连续出现多个完整的 `TRAINING_RSI` 对象，每个对象都须带标记。原生测量直接核验原始回执和日志摘要，在 `evidence.multi_event_lines` 记录端点、行号和对象数。用 `experiment.diagnose` 的 `markers` 查询可按 `line` 和 `ordinal` 定位。截断、重复字段、对象之间夹杂其他内容时整行验证失败。保留原始文件，不得将清洗后的副本用作回执日志。

MFU 由每步单卡 TFLOP/s 乘相应步时后求和，除以窗口总时长和同精度单卡峰值，再换算成百分比。核实每步速率和步时覆盖范围、路由和重计算的 FLOPs 口径，详见[性能统计](tools.md)。

~~~text
TRAINING_RSI {"kind":"log_span","iteration":1,"time_steps":1,"loss_steps":1}
TRAINING_RSI {"kind":"update","iteration":1,"sample_id":"…","mask_id":"…","loss_mask_id":"…","initial_id":"…","tokens":123,"reported_tokens":123,"positions":128,"updated":true}
TRAINING_RSI {"kind":"peak","device":"device-id","source":"allocator","bytes":123456}
TRAINING_RSI {"kind":"implementation","digest":"…"}
~~~

- update 是本次真实更新的全局记录，每步仅一份。用 [batch_identity.py 和 parameter_identity.py](tools.md) 生成可复查的样本、掩码、最终损失掩码和初态证据。记录覆盖范围、实际分母和成功更新信号。保留原始分片以供复查。缺失信息留空缺，不填占位符。peak 是每设备每来源一次的实测峰值，标明采样或分配器口径。implementation 为每端一条，记录实际生效的实现和配置组合摘要，不包含随启动变化的端口等。
- 在二值掩码训练中，tokens 和 loss_mask_id 来自实际损失计算处的最终掩码。reported_tokens 是框架独立报告的同范围分母，不能由 tokens 复填。原始记录未提供独立计数时保留步时和位置吞吐，标明工作量缺口，不据此计算有效吞吐及同工作量收益。全局总数相同仍须查逐微批偏差。
- batch 的 input 为本轮 JSON 文件路径。传入 merge_update 所需的 replicas、dp、micro_batch、micro_batches 和独立的 losses。replicas 是各 DP rank 的输入行，losses 是各 DP rank 逐微批的 read_loss 结果。只有输入时返回 input_mask 和不含最终掩码的 fields，loss 为 null。详见[采集方法](tools.md)。parameters 的 input 为 align 的 expected、left 和 right。memory 的 input 为 live_memory.py 的完整生命周期数组。residual 按同口径 metrics 计算实测减预测，bound_before_intent 表示是否提交前已绑定。检查 warnings 与 excluded_metrics。显式单位冲突的指标不计算残差，其余匹配项可单独核对。
- 只有日志时用 preview，提供 log、adapter、total、window，可传 reference_log、reference_total、atol、rtol。它只做离线诊断。正式 training 自动读取全部参与端的本轮回执与日志。修正用同一 id 和 expected 重新测量。修订参考后，须针对新参考重算依赖它的测量。不得通过放宽任务阈值来取得通过。
- pairs 的每对按真实顺序填写版本和 A/B 角色，核对独立运行、同设备、共同数值参考、工作量证据、实现摘要、同计时窗口和全程校验。bindings 记录实际作业与提交时的候选、基线引用。shared_candidate 表示同一候选编号出现在两组中。printed_arguments 始终按 A 对照 B，within_arm 对照各组首次执行和本次的参数表。仍需按任务检查实际生效路径。过期配对不能用于当前报告。
- 若多份测量分别登记为 reference，在 pairs 的同一次调用中传入你选定的独立 reference 版本及任务规定的 atol、rtol。工具从原始回执统一复核含预热在内的逐步工作量与损失，保留计时窗口及原测量。control_checks 按版本列出误差和步号。已有对照必须与指定参考及容差一致。参考或成员被修订后需重新配对。只想查看可比性时用 diagnostic_only=true。
- window_rows 在计时窗口内按相同迭代编号列出两侧打印值、A 减 B 的毫秒差和可用的时间戳与行号。diagnose 事件中的 warning_local_stamp 保留分配告警的本地月日和时间。各端时钟未据此校准。告警没有自动归属到某次更新。
- 组内候选引用、登记附件或实现摘要不一致时，传 diagnostic_only=true 只读复核。binding_checks 分开列出候选版本、仅一侧登记的路径、同路径摘要变化和实际报告的实现摘要变化。仍校验原件、更新、数值、窗口、设备和执行顺序。此模式不写 comparison，不能作为正式验收。

## 轨迹 profile

在训练进程中使用[单步采集入口](parallel-profile.md)，一次完成采集、构图、回放。stage 的 modules 传 ["profile_step"] 会同时暂存依赖和回放源码。延后处理时用 step 读取已结束采集的根目录。结果中的 graph 和 replay_dir 分别传给查询的 graph 和 replay。

用 ranks 声明要核对的设备进程清单。区分清单 ranks 和参与当前图的 included_ranks，结合 partial_labels、gaps 与 cross_rank_links 核对事件身份与缺失依赖。存在跨 rank 边仅说明图里有约束。核对 replay_error_ms 时同时看实测步的边界，反事实回放另查 parent_scope 与候选的独立证据。

~~~json
{"action":"step","input":"sample","ranks":[2,7],"output":"review","workers":2}
{"action":"build","shards":[["a.json","a-launch.json"],["b.json","b-launch.json"]],"reports":["collective.json"],"workers":2,"output":"graph"}
{"action":"replay","graph":"graph","output":"observed","workers":2,"options":["--measured-ms","123"]}
{"action":"query","graph":"graph","view":"overview","replay":"observed"}
{"action":"events","graph":"graph","filters":{"rank":[0],"limit":20,"path":true},"replay":"observed"}
{"action":"query","graph":"graph","view":"group","filters":{"by":["rank","phase","microbatch"],"phase":"forward","microbatch":0,"limit":20}}
{"action":"critical_path","input":"dag.json","filters":{"zero":["event-id"]}}
{"action":"critical_path","input":"dag.json","filters":{"measured_ms":85,"scenarios":{"one":{"op":15},"other":{"transfer":10},"joint":{"op":15,"transfer":10}}}}
~~~

本地文件相对本轮根目录。归一化和依赖取证见[分片与并行回放](parallel-profile.md)。query 的 view 还支持 group、events、links、gaps。filters 使用 profile_query.py 的参数名，列表可多选。大数据驻留远端时直接在数据所在端运行对应独立工具。

交接一次集合通信时，把同图、同一步、同组同序号的 `events` 原始响应保存为文件。使用组网记录给出的组成员全局 rank，单独查询全组，不沿用路径、单卡、时间窗等筛选。下例的组成员为 2 和 7。

```json
{"action":"collective","input":"events.json","ranks":[2,7],"sources":["profile/step@1"]}
```

从多组事件中定位时，可传 `profile(action="collective",input="mixed.json",event="r12:2283251",sources=[...])`。只核对该事件所在组、序号、操作。excluded_rows 是排除的其他事件数。优先核实原始 detail.comms.members，已明确给出时可省 ranks，冲突时拒绝统计。工具不会从已看到的 rank 反推完整成员。若结果含 query，用其 view 和 filters 在原图补查，保留新响应并重验。

交接时引用返回的 `ref`。工具保留输入指纹和事件定位。成员缺失、多出、重复或事件索引冲突时不计算跨度，查清分页、过滤条件和事件绑定后再判断。原始设备起点与终点跨度 `raw_start_span_ns`、`raw_end_span_ns` 未校正跨机时钟，不能直接计为等待时间或可回收收益。文件内容与组成员由调用者提供。

原图留在采集端时，将本轮生成的 `analysis/summary.json` 复制到本地工作区。用 `profile(action="summary", input="work/summary.json", sources=[...])` 关联问题或采样作业的精确版本。回执含摘要文件 SHA-256、覆盖、回放误差与路径片段。`graph_verified=false` 表示只检查了摘要内部的一致性。远端路径不会在本地打开。要核对事件、等待或缺口，在原图所在端查询，保留命令和结果，核对 graph_id。

已有本轮事件 DAG 时，直接用 critical_path。filters.scenarios 可批量传入若干组假设，各组均从原图出发。每项的键是实际事件 ID，值是修改后的总毫秒数。检查基准回放误差、各组路径变化和 savings_ms。示例中的 op 与 transfer 需要换成图内真实 ID。路径转移后，联合收益可能与分别节省的时间之和不同。模拟不会证明假设可实现。依赖、资源序列或事件集合变化时传完整 candidate 图。

对原生作业，experiment 的 diagnose 和 Megatron 的 measure training、verify 可返回 printed_settings。它按端列出日志中明确打印的部分训练参数和行号，包括批量、并行度、重算和训练步数。核对提交的候选与预测版本后，另外查实际加载及执行证据。字段缺失、字段重复、参数表不完整或类型不匹配时不推断取值。额外参数仍可通过 compare_id 找变化位置。此视图随查询生成，不改写历史测量。

## 核对证据引用

用 research 的 get 或 read 核对已结算的原生作业时，run_facts 返回逐端回执、可识别的 printed_settings 和本次自动复算的测量版本。read_only_query 只给出可独立执行的复核方法。输出附有关联问题时，按当前作业版本查来源。只读账本的 ledger_only 模式不复算原件。

读取当前 evidence 时，若来源直接引用可见的原生 diagnostic 作业或其终态，timer_coverage 会复核已结算作业的端点回执、命令与日志摘要。header_counts 是全部表头数，selected_table_counts 是可关联迭代的表数。缺失、过期或校验失败的端点单独记录，不按零处理。按 read_only_query 读取逐项明细并选择窗口。没有直接引用、读取旧证据或使用 ledger_only 时不自动查日志。

创建候选、登记测量或 get 读取这两类当前版本时，linked_questions 会显示沿直接或间接来源记录的 question、gaps、unverified 及直接引用本对象的问题。仅查本调查可见的记录，不经过交接笔记和总报告扩展来源。worker_sources 指原记录引用的 Worker 交付，delegated_to 指直接引用该问题版本的后续委托。revises_inputs 说明原输入有修订，on_current_path 说明这份问题版本能否沿当前可见的精确版本路径找到。历史问题可能已被后续实验回答，应结合原件重新判断。版本核验和只读测量复算相互独立。

写入 evidence 或用 research 的 get 读回时，measurement_links 按当前可见版本重算。direct_measurements 为直接引用的测量数量。submissions 按账本提交顺序列出候选、登记附件数、计时窗及原测量值。它不确认端点实际加载顺序。unavailable_or_stale 单列不可用或已失效的引用。

registrations 列出直接引用或成员有交集的有效 comparison 记录。cited 表示正文所附来源是否直接引用该配对，same_measurement_set 只比较版本集合。outside_registered_pairs 表示未纳入这些配对的直接测量。多组配对的并集不能证明某一次分组成立。无测量引用时仍可记录观察，回执不解析自然语言和文件中的数字。配对由 Agent 指定，诊断模式不写 comparison。用 report 重新核对原件。

## 交付 report

主 Agent 调用 generate，工具回读原始证据，计算用量、校验配对并生成 delivery/measurements.json 和 delivery/measurements.md。reporting/measurements.py 可独立从 JSON 快照渲染 Markdown。board 中 report/measurements 的 needs_recompute 标明需要重新生成的快照。收尾时 research 的 finish 单独调用，summary 仅填结论、局限和复现材料路径。complete 会再次复核并附上当前表格。只要有未查清的作业或成功训练缺测，先核实或明确 blocked。

提交前区分训练测量和观测器调试。仅验证插桩的作业用 purpose=diagnostic，不参与计分。已提交的训练不可事后改作诊断。

generate 的 unmeasured_training 列出成功退出但未登记测量的全部训练。若已有同协议的测量，可用 `report(action="audit", settings_from="measurement/A@1")` 批量只读试解析。它沿用指定版本的窗口、总步数、日志端点等参数，不沿用对照或容差。协议不同需分开复核。parsed 仅表示解析成功，workload_complete 也不能单独证明数值可比。逐项用 measure(training) 核实可登记的原件，无法核实则明确 blocked。不要因一项失败推断其他作业也缺少相同的证据。

## 回读本会话工具原文

问题研究的主会话和独立调查会话在大段 shell、shell_jobs、read_file 回包中显示首尾与省略区间。判断某个字段或调用是否存在前，按提示展开。用 `research(action="page", ref="预览中的 out-…", find="关键字")` 定位首次匹配，match 为 -1 表示后续无匹配。从匹配位置加 1 可继续查下一处。按字符区间读取用 start 和 length，起点从 0 计，end 不包含在返回片段中。不传 find 和 length 时从 start 读到末尾。这里只能查当前会话的已分页结果，保留工具当时返回的原文，不能补全上游命令本身没有输出的内容。给其他调查者交接时用证据版本与文件。

自动观察中 research_context.unchanged 仅列出已展示且内容未变的问题版本。用 research 的 questions 重读当前问题，用 get 查指定版本。来源修订、收到新调查或恢复上下文时保留完整问题。

## 按回执读交接

`research(action="handoff", after="worker/…@版本")` 读取该次公开回执、结构化交接和 outputs 声明的研究记录。旧版回执按原委托关联公开产物。调查者仅可展开自己委托列明的回执。原文件、作业和测量按引用另核。summary_truncated 表示自动卡片仅含开头，不能据此推断结论。来源、交付记录或记录的直接依据已修订时返回 revised_inputs，旧版自述和正文不再随卡片派发。逐条核实新旧版本再决定如何接续。要读本调查更广的反馈，请单独用 investigation。

## 复核诊断配对的实际顺序

问题研究下，主会话每次成功查询 `measure(action="pairs", diagnostic_only=true, ...)` 时，工作流在内存中保留该组请求。查询不写账本。下次生成报告时按原件重算，将结果单列在 measurements.json 的 diagnostic_pairs 和测量表的「仅诊断」小节。已发布的请求可以随报告在恢复后重算。正式 comparison 已涵盖同一请求时不重复列出。已修订的测量不能替换旧请求的版本，需要重新选定测量再查询。

按 order_check.orders 引用所选配对的实际提交顺序。即使两次都提速，若均是 AB 也缺少候选先行的对照。提交时刻相同或配对穿插时按对应状态保留限制。不能重新配对或把同次作业重复当作独立样本。诊断配对不会抵消初态、计时和实现核验的缺口。
