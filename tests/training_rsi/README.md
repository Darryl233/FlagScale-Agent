# TrainingRSI 离线回归

回放输入在 [fixtures/replay.yaml](fixtures/replay.yaml)，仅供开发测试。不要在真实训练任务中引用其配置、数据或优化建议。

从仓库根目录运行 `python -m pytest -q tests/training_rsi`，验证模拟训练、角色派发、输入隔离、受限远程执行和中断恢复。以下命令可单独验证合成回放，无需 GPU 或模型服务。

```bash
root=$(mktemp -d)
python flagscale_agent/skills/training-rsi/scripts/run.py run tests/training_rsi/fixtures/replay.yaml --root "$root/search" --offline
python flagscale_agent/skills/training-rsi/scripts/run.py status "$root/search"
python flagscale_agent/skills/training-rsi/scripts/run.py resume "$root/search"
python flagscale_agent/skills/training-rsi/scripts/run.py export "$root/search" --out "$root/delivery"
python flagscale_agent/skills/training-rsi/scripts/run.py reproduce "$root/delivery/reproduce" --root "$root/fresh"
cat "$root/delivery/comparison/summary.md"
```

[离线样例](fixtures/replay.yaml)的时间、loss、显存和数据标识全部为合成数据。应看到 20 次模拟启动、0 次失败、`stable_speedup`。初始基线的重算与通信并发，移除 70 ms 的重算预计节省 10 ms，样例给出的实际差值为 8 ms。再次 `resume` 不会追加实验。单独 `reproduce` 只做一次独立启动和数值核验，提速结论来自搜索中的配对复测。

| 想核对的内容 | 文件 |
|---|---|
| 运行条件、参考、基线、最终选择 | `search/task.json`、`delivery/history/refs.jsonl` |
| 决策与版本记录 | `delivery/history/{turns,choices,job_results,decisions,opportunities,plans,orders}.jsonl`，有记录才生成对应文件 |
| 预测、验证与波动 | `delivery/history/{predictions,feedback,reviews,experiments,comparisons}.jsonl`、`delivery/comparison/metrics.json` |
| 原始训练回执及大轨迹 | `search/runs/<run_id>/`，导出包的 `delivery/history/runs/<run_id>/` 保留回执、运行参数和采集摘要，大轨迹留在采集节点 |
| 复跑所需的输入 | `delivery/reproduce/` 下的任务快照、配置、方案、数值参考、摘要和可选补丁 |
