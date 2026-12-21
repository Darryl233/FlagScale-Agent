# TrainingRSI 离线回归

[offline.py](offline.py) 只接受 `cluster.backend: replay` 的测试任务。它用固定顺序回放合成数据，覆盖候选生成、配对复测和中断恢复，不需要 GPU、SSH 或模型服务。真实实验的参数和决策由实验任务书和 Agent 提供。不要将 [fixtures/replay.yaml](fixtures/replay.yaml) 的配置、耗时或优化建议带入真实实验。

从仓库根目录运行 `python -m pytest -q tests/training_rsi` 可执行整个测试集。单独验证回放时，先用测试入口启动，再用 Skill 入口查看记录、导出和独立复跑。

```bash
root=$(mktemp -d)
task=tests/training_rsi/fixtures/replay.yaml
cli=flagscale_agent/skills/training-rsi/scripts/run.py

python tests/training_rsi/offline.py "$task" --root "$root/search"
python "$cli" status "$root/search"
python "$cli" export "$root/search" --out "$root/delivery"
python "$cli" reproduce "$root/delivery/reproduce" --root "$root/fresh"
cat "$root/delivery/comparison/summary.md"
```

如果中途停止，用同一份任务和同一目录再次执行 `python tests/training_rsi/offline.py "$task" --root "$root/search"`。驱动会校验任务快照、接续未完成的回执，并复用已完成的结果。修改过任务后请使用新目录。Skill 的 `resume` 不会继续执行测试策略。

样例应产生 20 次模拟启动、0 次失败，结果为 `stable_speedup`。基线的重算与通信重叠，移除 70 ms 的重算预计节省 10 ms，样例给出的实际差值为 8 ms。再次执行同一回放命令不会追加实验。独立 `reproduce` 只做单次复跑和数值核验，提速结论来自搜索中的配对复测。

| 核对内容 | 文件 |
|---|---|
| 运行条件、参考、基线、最终选择 | `search/task.json`、`delivery/history/refs.jsonl` |
| 回放决策与版本记录 | `delivery/history/{decisions,opportunities,plans,orders}.jsonl` |
| 预测、验证与波动 | `delivery/history/{predictions,feedback,experiments,comparisons}.jsonl`、`delivery/comparison/metrics.json` |
| 原始模拟回执与采集摘要 | `search/runs/<run_id>/`、`delivery/history/runs/<run_id>/` |
| 独立复跑用的任务、方案、数值参考、摘要和可选补丁 | `delivery/reproduce/` |
