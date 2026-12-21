"""Portable artifacts and provenance. Never present a simulated result as hardware data."""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import yaml

from .state import digest, encode, publish, read
from .task import require


def export(state, out: Path):
    status = state.status()
    require(status["outcome"], "resume the task before exporting")
    require(not out.exists(), f"destination already exists: {out}")
    runs = state.rows("experiments")
    for run in runs:
        src = state.root / "runs" / run["run_id"] / "receipt.json"
        require(digest(read(src)) == run["receipt_digest"], f"receipt changed: {src}")
    out.mkdir(parents=True)
    history = out / "history"
    groups = defaultdict(list)
    for entry in state.history():
        groups[entry["kind"]].append(encode(entry))
    for group, rows in groups.items():
        publish(history / f"{group}.jsonl", "\n".join(rows) + "\n")
    for run in runs:
        folder = state.root / "runs" / run["run_id"]
        dest = history / "runs" / run["run_id"]
        dest.mkdir(parents=True)
        for filename in (
            "receipt.json",
            "launch.log",
            "command.json",
            "train.yaml",
            "profile/summary.json",
            "profile/profile-plan.json",
        ):
            if (folder / filename).is_file():
                (dest / filename).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / filename, dest / filename)
        for record in [*folder.glob("rank_*.json"), *folder.glob("job/runs/*/validation.json")]:
            shutil.copyfile(record, dest / record.name)
    comparisons = state.rows("comparisons")
    metrics = dict(
        status,
        comparisons=comparisons,
        feedback=state.rows("feedback"),
        measurements=[
            {
                k: r[k]
                for k in (
                    "run_id",
                    "plan_id",
                    "kind",
                    "mean_ms",
                    "within_run_sd_ms",
                    "tokens_s",
                    "peak_gib",
                    "headroom_gib",
                    "errors",
                    "reason",
                    "device_seconds",
                )
                if k in r
            }
            for r in runs
        ],
        reference=state.get("refs", "reference"),
        wall_seconds=state.get("refs", "end") - state.get("refs", "start"),
    )
    sim = status["backend"] == "replay"
    label = "SIMULATION / 离线回放" if sim else "Ascend 910C"
    lines = [
        f"# TrainingRSI · {label}",
        "",
        f"任务 `{status['task_id']}` 结果 `{status['outcome']}`",
        f"基线 `{status['baseline']}`，交付版本 `{status['best']}`。",
        f"共 {status['runs']} 次运行，{status['failed']} 次未通过，"
        f"{status['device_hours']:.5f} {'模拟' if sim else ''}卡时。",
        "",
    ]
    if sim:
        lines.extend(["以下数据由合成样例产生，不能用于判断硬件性能。", ""])
    for c in comparisons:
        lines.append(
            f"- {c['purpose']} · {c['control']} → {c['candidate']}，"
            f"步时降幅 {c['step_reduction']:.2%}，吞吐变化 {c['throughput_gain']:.2%}，"
            f"波动阈值 {c['noise_ms']:.3f} ms，{'稳定提速' if c['stable'] else '未确认稳定提速'}。"
        )
    lines.extend(
        ["", "| 运行 | 用途 | 方案 | 步时 ms | 最高峰值 GiB | 结果 |", "|---|---|---|---|---|---|"]
    )
    for r in runs:
        lines.append(
            f"| {r['run_id']} | {r['kind']} | {r['plan_id']} | {r.get('mean_ms', '-')} | "
            f"{max(r.get('peak_gib', ['-']))} | {r.get('reason', 'OK')} |"
        )
    publish(out / "comparison/summary.md", "\n".join(lines) + "\n")
    publish(out / "comparison/metrics.json", metrics)
    if status["best"]:
        rep = out / "reproduce"
        plan = state.get("plans", status["best"])
        publish(rep / "manifest.json", plan)
        if "patch" in plan["edits"]:
            publish(
                rep / "changes.patch",
                state.task["search"]["patches"][plan["edits"]["patch"]]["diff"],
            )
        rid = metrics["reference"]
        reference = state.get("references", rid) or read(state.root / "runs" / rid / "receipt.json")
        publish(rep / "reference.json", reference)
        publish(
            rep / "checksums.json",
            dict(task=digest(state.task), plan=digest(plan), reference=digest(reference)),
        )
        publish(rep / "train.yaml", yaml.safe_dump(plan["config"], sort_keys=False))
        publish(rep / "task.json", state.task)
        publish(
            rep / "README.md",
            f"# {label}\n\n将 SKILL_DIR 设为 training-rsi Skill 的绝对路径，从此目录执行\n\n"
            '```bash\npython "$SKILL_DIR/scripts/run.py" reproduce . --root ./fresh-run\n```\n',
        )
    return metrics
