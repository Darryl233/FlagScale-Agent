# TrainingRSI 本地回归

从仓库根目录运行以下命令。

```bash
python -m pytest -q tests/training_rsi tests/test_skill_validation.py
```

- 原生集成使用 FlagScale-Agent 的 Skill 加载、计划审阅、Worker 子进程和恢复机制，不请求模型服务。
- [test_native.py](test_native.py) 在临时目录调用已注册的训练工具，使用本地 Python 子进程模拟两个前台端点。覆盖采样、断连取回、版本修订、预测绑定、回执被改、手填结果、过期配对、报告重算和 Profile 并行回放。测试中的吞吐和显存来自合成数据。
- `test_pasted_roles.py` 用终端粘贴事件提交完整任务书和路径指令，截取主会话、负责同一问题的两次 Researcher 委托和独立 Experiment 委托的首次模型请求，逐一核对系统提示、交叉污染、恢复和角色缺失时的表现。另模拟 80% 上下文压力、批量驱逐和旧会话恢复，核对两种模型接口下手册与同批工具输出可分别保留和释放。
- 启动检查在临时目录以本地替身执行任务书命令，验证直接传入 Markdown、冷启动目录独立、恢复时保留同一目录。
- 将工具单独复制到临时目录，以合成日志、CPU 张量、并发锁申请、依赖图和存储别名验证其行为。锁测试仅使用临时用户目录。
- 旧版任务解释器、动作协议和模拟训练后端已移除。这里不提交远端作业，测试结果不能证明实际设备、数值等价性或训练收益。
- 共享状态测试覆盖两类原生 Worker 的三个子进程写入同一本地数据库、并发冲突、原子回滚、原写入重试、历史快照、跨起点引用和事后修订。实验派发及测量内容使用固定样例。
- [test_question_evolution.py](test_question_evolution.py) 覆盖跨层问题、假设与反例，验证拆分、关联、合并与撤回、暂停重开、并发修订和跨研究线纠错。
- [test_continuity.py](test_continuity.py) 验证同问题多轮独立接续、联合方案由 Researcher 继续研究、修订后的回传、共享证据下的分支隔离、实验权限和旧合同恢复。原生集成用两个实际 Worker 进程跑通派单、候选登记、结构化回执、模拟测量和新上下文复查，模型由测试替身代替。
- `test_research_loop.py` 验证问题版本、共引与直接委托、反例和迟到的回执、上下文恢复、同一调查跨 Worker 接续与权限隔离。测试中的研究方向由调用者选择。
- 轨迹测试覆盖模拟 CUDA 导出、Chrome 与昇腾 CSV 解析、同流依赖、区间并集、跨流边、候选图回放、逐卡显存峰值变化和预测残差。
- 关键路径检查覆盖两 rank 完整合成链路、32 rank 合成集合通信、跨流同步、消息身份与别名冲突、缺失参与者和错误轨迹。可用 PyTorch 支持 ExecutionTraceObserver 时还会在本机 CPU 实际采集算子执行记录，核对原地写入前后的依赖。
- 分片图检查在有 C++17 编译器时对照单进程图，验证异步边界、时间余量、反事实、跨卡查询、分页、来源错配、同流重叠和环。

## 研究决策的离线多轮回放

从仓库根目录运行模拟主 Agent、Worker 回收、复核和收尾的测试，无需模型或训练设备。

```bash
python -m pytest -q tests/training_rsi/test_replay.py
```

用 [replay.py](replay.py) 比较不同决策策略时，选择同一份静止的会话副本和同一截点。输入目录需有 `search/state.sqlite` 和 `.flagscale/sessions/<session>/conversation_full.json`。消息索引 `stop` 对应第一条不读的消息，`revision` 是当时账本包含的最后一版。只有已投递过的版本才能通过 `redeliver` 再次送入本轮 Guard。

```python
from tests.training_rsi.replay import replay, replay_turns

with replay(root, session, stop=stop, revision=revision, redeliver=refs) as sim:
    # 可在 sim.rt.research_guard 安装本地复核替身。
    # 模拟同一进程接续时，恢复截点前已返回的只读共同窗口核验。
    # 模拟重启时跳过这一步，避免把进程内信息当作持久数据。
    sim.restore_diagnostics()
    log = replay_turns(sim, next_turn, rounds=6, worker_answer=answer)
```

- `next_turn(events, previous)` 自行维护上下文。首轮 `previous` 为空，之后先处理上一批工具回执，再处理当轮账本增量 `events`。返回含 `id`、`name`、`arguments` 的调用列表，返回空列表可提前结束。回放轮数由测试者设置。
- 可选的 `answer(role, goal, evidence)` 只接收问题和指定版本的证据摘要，返回简短调查意见。模拟回执标明未运行命令、未执行合同验收。未传回调不会派发 Worker。
- 测试者提供的回调应是可信的本地函数。回放器仅更新临时账本或返回截点前完全匹配的只读回执。外部操作和缺失数据返回 `UNKNOWN`，收尾只检查声明，不发布结果。日志仅保留动作名、已投递版本、未知项数量和收尾标记。并行回放请按进程隔离。
