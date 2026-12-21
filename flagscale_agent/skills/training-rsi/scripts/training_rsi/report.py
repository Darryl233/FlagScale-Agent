"""Portable artifacts and provenance. Never present a simulated result as hardware data."""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import yaml

from .environment import execution_spec, framework_adapter
from .state import digest, encode, publish, read
from .task import require
from .verify import measurement_for


def _check_comparisons(comparisons, runs):
    by_id = {r["run_id"]: r for r in runs}
    for row in comparisons:
        records = [by_id[rid] for rid in row["run_ids"]]
        require(
            all(r["valid"] and r["kind"] == "retest" for r in records)
            and len({r.get("comparison_id") for r in records}) == 1,
            "incompatible_measurements",
        )
        phase = "screen" if row["purpose"] == "baseline_tie" else "formal"
        require(
            all(r.get("window", {}).get("phase", phase) == phase for r in records),
            "incompatible_windows",
        )


def _reference(state, rid):
    require(rid, "missing formal reference for reproduction")
    reference = state.get("references", rid) or read(state.root / "runs" / rid / "receipt.json")
    m = measurement_for(state.task, "reproduce")
    require(
        reference["run_id"] == rid
        and reference["status"] == "passed"
        and not reference.get("errors")
        and reference["workload_id"] == state.task["workload_id"]
        and reference["profiler"] is False
        and len(reference["updates"]) == m["warmup_updates"] + m["timed_updates"],
        "missing complete formal reference for reproduction",
    )
    return reference


def _reproduction_task(state, reference):
    task = state.task
    if not execution_spec(task).pinned:
        return task
    facts = state.get("facts", "cluster")
    require(facts and facts["devices"] == reference["devices"], "devices_mismatch")
    origin_id = task["execution"].get("origin_id") or state.get("refs", "experiment_id")
    return dict(
        task, execution=dict(task["execution"], reproduce_nodes=facts["nodes"], origin_id=origin_id)
    )


def export(state, out: Path):
    status = state.status()
    require(status["outcome"], "resume the task before exporting")
    require(not out.exists(), f"destination already exists: {out}")
    runs = state.rows("experiments")
    comparisons = state.rows("comparisons")
    _check_comparisons(comparisons, runs)
    screen_ref = state.get("refs", "reference")
    formal_ref = state.get("refs", "formal_reference")
    if "screen" not in state.task["measurement"] or state.get("refs", "independent"):
        formal_ref = formal_ref or screen_ref
    reference = _reference(state, formal_ref) if status["best"] else None
    reproduction = _reproduction_task(state, reference) if reference else None
    framework = framework_adapter(state.task)
    identities = {}
    for run in runs:
        src = state.root / "runs" / run["run_id"] / "receipt.json"
        receipt = read(src)
        require(digest(receipt) == run["receipt_digest"], f"receipt changed: {src}")
        if run["valid"]:
            keys = ("devices", "environment", "initial_id", *framework.IDENTITY_FIELDS)
            identities[run["run_id"]] = {k: receipt[k] for k in keys if k in receipt}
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
            "nodes.json",
            "hostfile",
            "submitted.json",
            "submission-ack.json",
            "train.yaml",
            "profile/summary.json",
            "profile/profile-plan.json",
        ):
            if (folder / filename).is_file():
                (dest / filename).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / filename, dest / filename)
        for record in [*folder.glob("rank_*.json"), *folder.glob("job/runs/*/validation.json")]:
            shutil.copyfile(record, dest / record.name)
    sim = execution_spec(state.task).simulated
    label = "SIMULATION / 离线回放" if sim else state.task["hardware"]["model"]
    metrics = dict(
        status,
        platform=label,
        observed_model=(state.get("facts", "cluster") or {}).get("observed_model"),
        world_size=state.task["cluster"]["world_size"],
        workload_id=state.task["workload_id"],
        windows={k: measurement_for(state.task, k) for k in ("screen", "retest")},
        plans=[
            {k: plan[k] for k in ("plan_id", "config_id", "parent_plan_id", "opportunities")}
            for plan in state.rows("plans")
        ],
        identities=identities,
        comparisons=comparisons,
        feedback=state.rows("feedback"),
        reviews=state.rows("reviews"),
        measurements=[
            {
                k: r[k]
                for k in (
                    "run_id",
                    "plan_id",
                    "kind",
                    "valid",
                    "purpose",
                    "reference",
                    "comparison_id",
                    "window",
                    "mean_ms",
                    "within_run_sd_ms",
                    "tokens_s",
                    framework.THROUGHPUT,
                    "mfu_pct",
                    "peak_gib",
                    "capacity_gib",
                    "headroom_gib",
                    "errors",
                    "reason",
                    "device_seconds",
                )
                if k in r
            }
            for r in runs
        ],
        screen_reference=screen_ref,
        reference=formal_ref,
        wall_seconds=state.get("refs", "end") - state.get("refs", "start"),
    )
    lines = [
        f"# TrainingRSI · {label}",
        "",
        f"任务 `{status['task_id']}` · {metrics['world_size']} 卡 · 结果 `{status['outcome']}`",
        f"基线 `{status['baseline']}`，交付版本 `{status['best']}`。",
        f"共 {status['runs']} 次运行，{status['failed']} 次未通过，"
        f"{status['device_hours']:.5f} {'模拟' if sim else ''}卡时，总用时 {metrics['wall_seconds']:.1f} 秒。",
        "",
    ]
    if sim:
        lines.extend(["以下数据由合成样例产生，不能用于判断硬件性能。", ""])
    if framework.THROUGHPUT:
        peak = state.task["hardware"]["bf16_peak_tflops_per_device"]
        metrics["bf16_peak_tflops_per_device"] = peak
        lines.extend(
            [
                f"MFU 按计时窗口内的单卡 TFLOP/s 均值除以 {peak} 计算。",
                "",
            ]
        )
    for c in comparisons:
        verdict = "稳定提速" if c["stable"] else "未确认稳定提速"
        if c["purpose"] == "baseline_tie":
            verdict = "仅用于初筛排序"
        lines.append(
            f"- {c['purpose']} · {c['control']} → {c['candidate']}，"
            f"步时降幅 {c['step_reduction']:.2%}，吞吐变化 {c['throughput_gain']:.2%}，"
            f"波动阈值 {c['noise_ms']:.3f} ms，{verdict}。"
        )
    lines.extend(
        [
            "",
            "| 运行 | 用途 | 方案 | 窗口 | 步时 ms | 有效 token/s | MFU | 最高峰值 GiB | 结果 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in runs:
        window = "-"
        if w := r.get("window"):
            phase = "初筛" if w["phase"] == "screen" else "正式"
            window = f"{phase} {w['start']}–{w['start'] + w['count'] - 1}"
        mfu = f"{r['mfu_pct']:.2f}%" if "mfu_pct" in r else "-"
        tokens = f"{r['tokens_s']:.1f}" if "tokens_s" in r else "-"
        step = f"{r['mean_ms']:.3f}" if "mean_ms" in r else "-"
        lines.append(
            f"| {r['run_id']} | {r['kind']} | {r['plan_id']} | {window} | {step} | {tokens} | {mfu} | "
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
        publish(rep / "reference.json", reference)
        publish(
            rep / "checksums.json",
            dict(task=digest(reproduction), plan=digest(plan), reference=digest(reference)),
        )
        publish(rep / "train.yaml", yaml.safe_dump(plan["config"], sort_keys=False))
        publish(rep / "task.json", reproduction)
        publish(
            rep / "README.md",
            f"# {label}\n\n将 SKILL_DIR 设为 training-rsi Skill 的绝对路径，从此目录执行\n\n"
            '```bash\npython "$SKILL_DIR/scripts/run.py" reproduce . --root ./fresh-run\n```\n',
        )
    return metrics
