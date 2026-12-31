"""Render measurement facts from a verified report snapshot as Markdown."""

import json
import sys


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.8g}"
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False, sort_keys=True).replace("|", "\\|")
    return str(v).replace("|", "\\|").replace("\n", " ")


def initial_scope(measurement):
    """No identity string, counter or collector declaration verifies the complete model."""
    evidence = measurement.get("evidence", {})
    numerical = measurement.get("numerical", {})
    result = {"observed": evidence.get("initial_identity", {}).get("scope", "unknown")}
    if numerical:
        result["reference"] = evidence.get("reference_initial_identity", {}).get("scope", "unknown")
    if any(value in ("sampled", "partial") for value in result.values()):
        result["diagnostic_only"] = True
    compared = "initial_id" in numerical.get("compared_fields", [])
    result["verification"] = "id_only" if compared else "not_compared"
    return result


def numerical_use(measurement):
    """State the coverage of this record only, without promoting it to a paired result."""
    evidence = measurement.get("evidence", {})
    if measurement.get("failed_steps"):
        return "仅诊断，逐步核对未通过，不能作为收益证据"
    if (
        measurement.get("workload_complete") is not True
        or evidence.get("missing")
        or evidence.get("reference_missing")
    ):
        return "仅诊断，本次或对照工作量证据不全，不能作为收益证据"
    identity = initial_scope(measurement)
    if identity.get("diagnostic_only"):
        return "仅诊断，初态覆盖有限，不能作为收益证据"
    if not measurement.get("numerical"):
        return "独立测量，未对照"
    if identity["verification"] != "id_only":
        return "仅诊断，尚未比对初态 ID"
    return "已核对记录字段与初态 ID，性能可比性另核"


def scope(measurement):
    """Describe what was actually checked, independently of any baseline decision."""
    settings = measurement.get("settings", {})
    evidence = measurement.get("evidence", {})
    perf = measurement.get("performance", {})
    numerical = measurement.get("numerical", {})
    logged = bool(evidence.get("log_span_warning") or evidence.get("reference_span_warning"))
    failed = measurement.get("failed_steps", [])
    mismatches = sorted(
        {key for update in numerical.get("updates", []) for key in update["mismatched"]}
    )
    return {
        "numerical_use": numerical_use(measurement),
        "attempt": measurement.get("attempt"),
        "total": settings.get("total"),
        "window": measurement.get("window"),
        "reference": settings.get("reference") or settings.get("reference_log"),
        "compared_steps": numerical.get("comparison"),
        "initial_id_compared": "initial_id" in numerical.get("compared_fields", []),
        # Historical window-only summaries contain no observation or numerical fields.
        **({"initial_identity": initial_scope(measurement)} if evidence or numerical else {}),
        "mismatched_fields": mismatches,
        "failed_steps": failed,
        "workload_complete": measurement.get("workload_complete"),
        **(
            {"all_updates_reported": "updated" not in evidence["missing"]}
            if isinstance(evidence.get("missing"), list) and settings.get("total")
            else {}
        ),
        **{k: evidence[k] for k in ("missing", "reference_missing") if evidence.get(k)},
        "log_span": evidence.get("log_span"),
        **{
            k: evidence[k]
            for k in ("aggregate_spans", "reference_aggregate_spans")
            if evidence.get(k)
        },
        "printed_only": logged,
        "loss_source": evidence.get("loss_source", "loss"),
        "peak_tflops_per_device": settings.get("peak"),
        "mfu_source": "logged_tflops" if "mfu_percent" in perf else None,
    }


def _initial_label(identity):
    names = {
        "unknown": "覆盖未知",
        "sampled": "抽样",
        "partial": "部分覆盖",
        "full_declared": "自述完整",
    }
    parts = ["仅比对 ID" if identity["verification"] == "id_only" else "未比对 ID"]
    parts.append("本次" + names[identity["observed"]])
    if "reference" in identity:
        parts.append("参考" + names[identity["reference"]])
    if identity.get("diagnostic_only"):
        parts.append("仅诊断")
    return "，".join(parts)


def _argument_review(label, tables):
    if not tables:
        return f"  - {label} 没有可核对的打印参数表。"
    changes, gaps = {}, []
    for node, item in tables["endpoints"].items():
        if "changed_lines" in item:
            changes[node] = list(item["changed_lines"])
        if (
            "changed_lines" not in item
            or item.get("unpaired_lines")
            or any(item[k]["unparsed_lines"] for k in ("reference", "observed"))
        ):
            gaps.append(node)
    return f"  - {label} 唯一配对字段中打印值有变化的字段为 {fmt(changes)}。缺表或覆盖不全的打印端为 {fmt(gaps)}。"


def _peak_ranges(peaks):
    """Compact presentation only. Per-device data stays in the companion JSON."""
    return (
        "，".join(
            f"{source}（{len(values)} 卡）{min(values.values())}–{max(values.values())}"
            for source, values in sorted(peaks.items())
            if values
        )
        or None
    )


def render(snapshot):
    registered = [
        c for c in snapshot["comparisons"] if c.get("ref") and not c.get("diagnostic_only")
    ]
    covered = {r for c in registered for p in c["pairs"] for r in p["ids"]}
    outside = [r for r in snapshot["measurements"] if r not in covered]
    lines = [
        "## 训练测量",
        "",
        f"当前已核验的配对记录共 {len(registered)} 条，覆盖 {len(covered)} 个测量版本。"
        "下表逐项列出测量，配对差值仅使用各组列明的版本。",
        *([f"未纳入这些配对的测量为 {fmt(outside)}。"] if outside else []),
        "",
        "| 测量版本 | 作业 | 总步数 | 计时步 | 均值 ms | 标准差 ms | 位置/s | 有效 token/s | 单卡日志 TFLOP/s | 单卡峰值 TFLOP/s | 日志折算 MFU % | 已观测各卡显存峰值范围 B | 本次核验范围 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for name, m in snapshot["measurements"].items():
        p, evidence = m["performance"], m["evidence"]
        s = scope(m)
        values = (
            name,
            s["attempt"],
            s["total"],
            m["window"],
            p["mean_step_ms"],
            p["step_sd_ms"],
            p.get("positions_s"),
            p.get("tokens_s"),
            p.get("mean_tflops_per_gpu"),
            m.get("settings", {}).get("peak"),
            p.get("mfu_percent"),
            _peak_ranges(evidence["peak_bytes"]),
            s["numerical_use"],
        )
        lines.append("| " + " | ".join(map(fmt, values)) + " |")
    lines += [
        "",
        "计时窗口含首尾步。同一作业的多个窗口只代表一次运行。MFU 依赖单卡峰值和日志 FLOPs 口径。"
        "未指定单卡峰值时不推算 MFU。逐卡显存峰值见 measurements.json 的 measurements 各版本下 evidence.peak_bytes。",
        "",
        "| 测量版本 | 数值对照 | 核对步 | 初态 ID | 不符字段 | 最大 loss 误差 | 未通过步 | 工作量字段 | 计时与 loss |",
        "|---|---|---|---|---|---:|---|---|---|",
    ]
    for name, m in snapshot["measurements"].items():
        s = scope(m)
        bounds = s["compared_steps"]
        basis = "单步计数" if s["log_span"] == "single_step" else "按输入行"
        if s["log_span"] == "mixed":
            basis = "窗内单步计时，含累计打印"
        basis = "仅日志值" if s["printed_only"] else basis
        if s["loss_source"] == "update_loss":
            basis += "（计时） / 逐次全局 loss"
        values = (
            name,
            s["reference"] or "未对照",
            [bounds["first"], bounds["last"]] if bounds else None,
            _initial_label(initial_scope(m)),
            s["mismatched_fields"] or None,
            m.get("numerical", {}).get("max_error"),
            s["failed_steps"] if bounds else None,
            "齐全" if s["workload_complete"] else "待核实",
            basis,
        )
        lines.append("| " + " | ".join(map(fmt, values)) + " |")
    lines += [
        "",
        "数值核对包含预热。初态 ID 仅核对标识，采集端声明和计数不能证明整模型初态等价。"
        "未对照的记录不证明基线合格。",
        "缺失项以 — 表示，未核实的观测不能用作收益。",
    ]
    for name, m in snapshot["measurements"].items():
        evidence = m["evidence"]
        for key, side in (("aggregate_spans", "本次"), ("reference_aggregate_spans", "参考侧")):
            if evidence.get(key):
                lines.append(
                    f"- {fmt(name)} {side}累计打印 {fmt(evidence[key])}。累计计时不计入窗口，累计损失不作为单步值。"
                )
        for key, side in (("missing", "本次"), ("reference_missing", "参考侧")):
            if evidence.get(key):
                lines.append(f"- {fmt(name)} {side}缺少工作量证据 {fmt(evidence[key])}。")
        if evidence.get("log_span_warning") or evidence.get("reference_span_warning"):
            if evidence.get("loss_source") == "update_loss":
                lines.append(
                    f"- {fmt(name)} 计时分母未核实。数值取当次全局 loss，另保留日志打印值。"
                )
                continue
            lines.append(
                f"- {fmt(name)} 自身或参考缺少日志累计步数。误差仅比较打印值，"
                "逐步 loss 与单步计时口径尚需核对。"
            )
    if missing := snapshot.get("unmeasured_training"):
        lines.append(
            f"- 成功退出但缺少测量的训练共 {len(missing)} 次，无法严格收尾。"
            + "、".join(f"`{run}`" for run in missing)
        )
    for r in snapshot["runs"]:
        lines.append(
            f"- {fmt(r['id'])} · {fmt(r['purpose'])} · {fmt(r['status'])} · {fmt(r['exits'])}"
        )
    lines.append(
        f"\n按各端起止时间估算的总设备小时为 {fmt(snapshot['device_hours'])}。跨节点估算依赖时钟同步。"
    )
    if snapshot["device_hours"] is None and snapshot.get("known_device_hours") is not None:
        lines.append(
            f"起止时间完整的作业小计 {fmt(snapshot['known_device_hours'])} 设备小时。"
            f"总量未知，未计入 {fmt(snapshot.get('incomplete', []))}。"
        )
    groups = snapshot.get("device_groups", [])
    if len(groups) > 1:
        lines.append("设备组按提交时声明的设备集合划分。实际设备映射需核对各作业原件。")
        lines.append(
            "各端提交与结束时间见 measurements.json 的 runs[].endpoint_receipt_times。"
            "这些时间来自各端时钟，未核实同步时不能判定跨机作业重叠。"
            "即使作业同时存在，也不能证明训练计算重叠。"
        )
        for index, group in enumerate(groups, 1):
            subtotal = ""
            if group["device_hours"] is None and group.get("known_device_hours") is not None:
                subtotal = f" · 已知小计 {fmt(group['known_device_hours'])} 设备小时"
            lines.append(
                f"- 设备组 {index} · {len(group['devices'])} 卡 · 作业 {fmt(group['attempts'])}"
                f" · 设备小时 {fmt(group['device_hours'])}{subtotal}"
            )
    if queries := snapshot.get("requested_checks"):
        lines.extend(
            [
                "",
                "## 主 Agent 指定的共同窗口复核",
                "",
                "按当前原件重算，误差取包括预热的全部共同更新。只作诊断，不能据此认定基线、实现一致或配对有效。",
                "",
            ]
        )
        for check in queries:
            args = check["request"]
            label = f"{args['observed']} 对 {args['reference']} · 计时 {args['window']} · 绝对/相对容差 {args['atol']}/{args['rtol']}"
            if check["status"] != "recomputed":
                lines.append(f"- {label} · 无法复核")
                continue
            span = check["compared_steps"]
            lines.append(
                f"- {label} · 核对 {span['first']}–{span['last']} 步 · 最大 loss 误差 {fmt(check['max_error'])}"
                f" · 所在步 {fmt(check['worst_steps'])} · 未通过步 {fmt(check['failed_steps'])}"
                f" · 不符字段 {fmt(check['mismatched_fields'])} · 工作量{'齐全' if check['workload_complete'] else '待核实'}"
            )
    if snapshot.get("same_group_checks") and not snapshot["comparisons"]:
        lines.append("\n无有效的正式配对记录。此报告未核验 AB 与 BA 两种顺序。")
    for c in [*snapshot["comparisons"], *snapshot.get("diagnostic_pairs", ())]:
        if c.get("unavailable"):
            lines.append(f"\n仅诊断，配对复核失败。{fmt(c['unavailable'])}")
            continue
        label = "仅诊断" if c.get("diagnostic_only") else c.get("ref", "")
        lines.append(f"\n### 配对测量 {fmt(label)}".rstrip())
        if control := c.get("control_request"):
            lines.append(
                f"本次配对共同数值参考为 {fmt(control['reference'])}，"
                f"绝对容差 {fmt(control['atol'])}，相对容差 {fmt(control['rtol'])}。原测量登记不变。"
            )
            for ref, result in c["control_checks"].items():
                lines.append(
                    f"- {fmt(ref)} · 核对 {result['compared_steps']} 步"
                    f" · 最大绝对误差 {fmt(result['max_error'])} · 所在步 {fmt(result['worst_steps'])}"
                )
        if check := c.get("order_check"):
            orders = "、".join(check["orders"] or []) or "未确定"
            note = {
                "ambiguous": "提交时间相同，无法区分先后",
                "interleaved": "配对互相穿插，不能确认为两对顺次试验",
                "both_orders": "所选配对含 AB 和 BA，尚需核对对照条件与其他作业干扰",
                "single_order": "只含一个方向，未覆盖 AB 和 BA 两种顺序",
            }[check["status"]]
            lines.append(f"按提交时刻排列的指定配对为 {orders}。{note}。")
        devices = c.get("device_scope")
        if devices and devices["same_declared_devices"] and not devices["control_matches_devices"]:
            lines.append(
                f"数值参考来自不同的设备组（{fmt(devices['control_attempt'])}），"
                "性能差值仅由下列同组作业计算。"
            )
        if "selected_submission_order" in c:
            if c.get("groups_in_submission_order") is None:
                lines.append("提交时间有重复，无法确定所选作业的完整先后顺序。")
            else:
                lines.append(f"所选测量按提交先后为 {fmt(c['selected_submission_order'])}。")
                if not c["groups_in_submission_order"]:
                    lines.append("以下分组的展示顺序与提交顺序不同。")
            lines.append("分组由调用者指定。两种顺序的结果同向仍可能存在顺序影响。")
        if c.get("printed_only"):
            lines.append(f"以下只比较日志打印值。待核实累计步数的记录为 {fmt(c['printed_only'])}。")
        for pair in c["pairs"]:
            lines.append(
                f"- {pair['order']} {fmt(pair['ids'])}，A 减 B 为 {fmt(pair['savings_ms'])} ms"
            )
            if pair.get("window_rows"):
                deltas = "、".join(
                    f"迭代 {row['iteration']} 为 {fmt(row['a_minus_b_ms'])} ms"
                    for row in pair["window_rows"]
                )
                lines.append(f"  - 按相同迭代编号核对打印值，{deltas}。")
            if pair.get("shared_candidate"):
                lines.append(
                    f"  - 两组都绑定了 {fmt(pair['shared_candidate'])}。候选编号无法区分 A 和 B，需核对实际加载的配置与实现。"
                )
            if "printed_arguments" in pair:
                lines.append(_argument_review("A 与 B", pair["printed_arguments"]))
            for arm, repeat in pair.get("within_arm", {}).items():
                lines.append(
                    _argument_review(f"{arm} 组与首次执行相比", repeat["printed_arguments"])
                )
        label = "按打印值折算，平均步时减少" if c.get("printed_only") else "平均步时减少"
        lines.append(
            f"\n{label} {fmt(c['step_reduction_percent'])}%，按步时比折算的吞吐变化为 "
            f"{fmt(c['equal_work_throughput_gain_percent'])}%。该折算假设工作量相同。"
        )
    if review := snapshot.get("same_group_checks"):
        lines.extend(["", "## 同组初筛复核", "", review["scope"], ""])
        if "baseline_declarations" in snapshot:
            declarations = snapshot["baseline_declarations"]
            if not declarations:
                lines.append("主 Agent 未登记 baseline。独立参考不代表已选作基线。")
            for item in declarations:
                ref = item["reference"] or "未绑定当前测量版本"
                operands = "、".join(item["measurements"]) or "无"
                lines.append(f"– 声明 {item['ref']} · 参考 {ref} · 直接关联的当前测量 {operands}")
            if declarations:
                lines.append("单个合格布局可作为起点，声明及引用本身不证明可比或最优。")
            lines.append("")
        lines.append(
            f"窗口 {review['window']}，逐步损失绝对容差 {review['atol']}，相对容差 {review['rtol']}。"
        )
        lines.append("")
        if not review["checks"]:
            lines.append("无覆盖此窗口的可核验同组记录。")
        for check in review["checks"]:
            refs = check.get("measurements") or [check.get("reference"), check.get("observed")]
            if "measurements" in check:
                lines.append(
                    f"– {' / '.join(refs)} · {check['status']} · {check.get('scope', '')}"
                    f" 缺项 {fmt(check.get('incomplete_fields'))}"
                )
                continue
            lines.append(
                "– "
                + " / ".join(refs)
                + " · "
                + check["status"]
                + " · 缺项 "
                + fmt(check.get("missing"))
                + (" · " + fmt(check["reason"]) if check.get("reason") else "")
                + " · 不同字段 "
                + fmt(check.get("mismatched_fields"))
                + " · 损失超差步 "
                + fmt(check.get("out_of_tolerance_steps"))
                + " · 最大 loss 误差 "
                + fmt(check.get("max_error"))
                + " · 所在步 "
                + fmt(check.get("worst_steps"))
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(json.load(sys.stdin)), end="")
