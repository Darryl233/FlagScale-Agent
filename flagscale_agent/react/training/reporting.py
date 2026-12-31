"""Recompute formal tables from endpoint evidence, not free-form state notes."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import tempfile
from importlib import import_module
from pathlib import Path

from . import diagnostics
from .measurements import Replay, pairs, terminal, times
from .receipts import unverified_native_receipts
from .store import SCRIPTS, measurement_order, objects, records

renderer = import_module(SCRIPTS + "reporting.measurements")
measurement_scope = renderer.scope
initial_scope = renderer.initial_scope
CONTROL_DEVICE_NOTE = "数值参考来自不同的设备组。性能差值仅比较声明设备相同的作业。"


def measurement_cost_hint(ref, data):
    """Project stored conditions and a read-only query. Do not rerun or register a model."""
    hint = (data.get("evidence") or {}).get("gtp_bounds")
    if not isinstance(hint, dict) or not hint:
        return {}
    view = dict(gtp_bounds=hint)
    if hint.get("mean_rows") is not None and "unavailable" not in hint:
        view.update(
            bounds_query=dict(tool="measure", action="bounds", observed=ref),
            compare_inputs="measure(cost) 同一 observed，另给 model.hardware 和 model.variants，首项 {}。",
        )
        control = data.get("settings", {}).get("reference")
        if control and data.get("numerical"):
            view["compare_inputs"] = (
                f'measure(cost) 传 observed="{control}"，model 传 hardware 和 '
                f'variants={{"ref":{{}},"trial":{{"observed":"{ref}"}}}}。公式排序与逐步核对分开。'
            )
    return view


def _pair_bindings(store, observations):
    """Keep assigned arms, submitted labels and printed configuration separate."""
    rows, initial = [], {}
    for group in observations:
        bindings, tables, repeats = {}, {}, {}
        for item in group:
            arm, run = item["arm"], item["attempt"]
            attempt = store.lookup(f"attempt/{run}@1")["data"]
            bindings[arm] = dict(
                measurement=item["id"],
                attempt=run,
                candidate=attempt.get("candidate"),
                baseline=attempt.get("baseline"),
            )
            tables[arm] = {}
            if attempt.get("jobs"):
                diagnostics.inspect_run(store, run, details=False, argument_tables=tables[arm])
            if arm not in initial:
                initial[arm] = (run, tables[arm])
            else:
                prior, reference = initial[arm]
                repeats[arm] = dict(
                    reference=prior,
                    observed=run,
                    printed_arguments=diagnostics.printed_arguments(reference, tables[arm]),
                )
        candidate = bindings["A"]["candidate"]
        rows.append(
            dict(
                bindings=bindings,
                shared_candidate=candidate
                if candidate and candidate == bindings["B"]["candidate"]
                else None,
                printed_arguments=diagnostics.printed_arguments(tables["A"], tables["B"]),
                within_arm=repeats,
            )
        )
    return rows


def _binding_delta(before, after):
    """Separate incomplete provenance from disagreements on recorded values."""
    a, b = before["artifacts"] or {}, after["artifacts"] or {}
    return dict(
        reference=before["attempt"],
        observed=after["attempt"],
        candidate_refs=[before["candidate"], after["candidate"]],
        shared_artifacts=sorted(a.keys() & b.keys()),
        reference_only=sorted(a.keys() - b.keys()),
        observed_only=sorted(b.keys() - a.keys()),
        changed_artifacts=sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
        implementation_digest_changes=sorted(
            n
            for n in before["digests"].keys() | after["digests"].keys()
            if before["digests"].get(n) != after["digests"].get(n)
        ),
    )


def comparison_devices(store, attempts, control):
    """Declared allocations only. Neither logged peaks nor endpoint names identify a group."""
    source = store.lookup(control)["data"]["attempt"]
    refs = [f"attempt/{name}@1" for name in attempts]
    control_ref = f"attempt/{source}@1"
    devices = {ref: frozenset(store.lookup(ref)["data"]["devices"]) for ref in {*refs, control_ref}}
    common = devices[refs[0]]
    same = bool(common) and all(devices[ref] == common for ref in refs)
    return dict(
        performance_attempts=refs,
        same_declared_devices=same,
        numerical_control=control,
        control_attempt=control_ref,
        control_matches_devices=same and devices[control_ref] == common,
    )


def pair_request_scope(rows, groups):
    """Show the ledger facts behind a failed pair request, without certifying it."""
    if not isinstance(groups, list) or not all(isinstance(g, list) for g in groups):
        return {}
    refs, arms = [], []
    for group in groups:
        for item in group:
            if (
                not isinstance(item, list)
                or len(item) != 2
                or not isinstance(item[0], str)
                or not item[0].startswith("measurement/")
                or item[1] not in ("A", "B")
            ):
                return {}
            refs.append(item[0])
            arms.append(item[1])
    labels = dict(zip(refs, arms))
    visible = {r["ref"]: r for r in rows}
    if len(labels) < 2 or not labels.keys() <= visible.keys():
        return {}
    order = measurement_order(visible.values(), refs)
    if order.get("source_order") != refs:
        return {}
    incomplete, failed, slots, gaps = {}, {}, {}, {}
    for position, ref in enumerate(refs, start=1):
        data = visible[ref]["data"]
        evidence = data.get("evidence")
        if not isinstance(evidence, dict):
            evidence = {}
        # A second measurement id can still be the very same submission.
        run = data.get("attempt")
        attempt = f"attempt/{run}@1"
        sources = [link for link in objects.inputs(visible[ref]) if link.startswith("attempt/")]
        if isinstance(run, str) and attempt in visible and sources == [attempt]:
            slots.setdefault(attempt, []).append(position)
            entry = visible[attempt]["data"]
            if entry.get("endpoints") and isinstance(evidence.get("implementations"), dict):
                if gap := implementation_gaps(data, entry):
                    gaps[ref] = gap
        if data.get("workload_complete") is False:
            incomplete[ref] = {
                k: evidence[k] for k in ("missing", "reference_missing") if evidence.get(k)
            }
        if steps := data.get("failed_steps"):
            failed[ref] = steps
    reused = {key: positions for key, positions in slots.items() if len(positions) > 1}
    submitted = order["submitted_order"]
    view = dict(
        comparison_written=False,
        scope="所选版本的账本摘要，未重验全部原件。分组标签由调用者提供，提交顺序不能证明执行顺序。",
        requested_arms=arms,
        submitted_arms=[labels[ref] for ref in submitted] if submitted else None,
        incomplete_workload=incomplete,
        failed_steps=failed,
        measurement_order=order,
    )
    if gaps:
        view["implementation_gaps"] = gaps
    if reused:
        view["repeated_attempt_positions"] = reused
        view["repeat_scope"] = "按请求顺序从 1 计数。同一作业重复测量不能作为独立复跑。"
    return view


def _check_member(replay, ref, request, results):
    """Complete missing checks on verified originals. Never replace a previous control."""
    from .screening import error_bounds

    m, rows = replay.verify(ref)
    if not request or ref == request["reference"]:
        return m, rows
    settings = m["settings"]
    if settings.get("reference"):
        if any(settings.get(k) != v for k, v in request.items()):
            raise ValueError(f"{ref}: existing numerical control or tolerance differs")
    else:
        m, rows = replay.compute(m["attempt"], {**settings, **request})
    results[ref] = dict(
        **error_bounds(m["numerical"]),
        compared_steps=len(m["numerical"]["updates"]),
        failed_steps=m["failed_steps"],
    )
    if m["failed_steps"]:
        raise ValueError(f"{ref}: failed validation against common control {results[ref]}")
    return m, rows


def requires_declared_initial(rt):
    rule = getattr(getattr(rt, "workflow", None), "screen_rule", None)
    return bool(rule and rule.get("require_declared_initial"))


def implementation_gaps(measurement, attempt):
    """Report only the existing endpoint check. A digest does not prove activation."""
    expected = set(attempt["endpoints"])
    observed = set(measurement["evidence"]["implementations"])
    if expected != observed:
        return dict(missing=sorted(expected - observed), unexpected=sorted(observed - expected))


def paired(
    replay, groups, *, diagnostic_only=False, control_request=None, require_declared_initial=False
):
    observations = []
    verified_against_control = {}
    if control_request:
        replay.verify(control_request["reference"], control=True)
    initial = {}
    printed_only = []
    submitted = {}
    checks = {}
    seen, common, builds = set(), set(), {}
    performance_runs = []
    for group in groups:
        pair = []
        previous = None
        for ref, arm in group:
            m, rows = _check_member(replay, ref, control_request, verified_against_control)
            run = m["attempt"]
            if any(m["evidence"].get(k) for k in ("log_span_warning", "reference_span_warning")):
                printed_only.append(ref)
            if run in seen or not m["workload_complete"] or m["failed_steps"]:
                raise ValueError(
                    f"{ref}: repeated attempt, failed validation or incomplete workload"
                )
            initial[ref] = initial_scope(m)
            if (
                require_declared_initial
                and not diagnostic_only
                and any(
                    initial[ref][key] != "full_declared"
                    for key in ("observed", "reference")
                    if key in initial[ref]
                )
            ):
                raise ValueError(
                    f"{ref}: initial_identity {initial[ref]}. "
                    "任务要求各侧明确声明模型初态覆盖。ID 字符串不包含采集范围。"
                    "可传 diagnostic_only=true 查看诊断差值。"
                )
            if initial[ref].get("diagnostic_only") and not diagnostic_only:
                raise ValueError(
                    f"{ref}: initial_identity {initial[ref]}. "
                    "Use measure(action='pairs', diagnostic_only=true, groups=...) "
                    "for sampled or partial initial coverage, including on the control."
                )
            seen.add(run)
            performance_runs.append(run)
            attempt = replay.store.lookup(f"attempt/{run}@1")
            if previous is not None and previous >= attempt["at"]:
                raise ValueError("use actual execution order in each pair")
            previous = attempt["at"]
            submitted[ref] = attempt["at"]
            a = attempt["data"]
            info = m["evidence"]["implementations"]
            if implementation_gaps(m, a):
                raise ValueError(f"{ref}: missing implementation digest per endpoint")
            binding = dict(
                attempt=run,
                candidate=a.get("candidate"),
                artifacts=a.get("artifacts"),
                digests=info,
            )
            if arm not in builds:
                builds[arm] = binding
            else:
                prior = builds[arm]
                checks[ref] = _binding_delta(prior, binding)
                if not diagnostic_only:
                    differences = [
                        k for k in ("candidate", "artifacts", "digests") if prior[k] != binding[k]
                    ]
                    if differences:
                        raise ValueError(
                            f"{ref}: arm {arm} differs from {prior['attempt']} in {differences}. "
                            "Use measure(action='pairs', diagnostic_only=true, groups=...) "
                            "to inspect labels, artifact coverage and runtime digests without publishing."
                        )
            common.add(
                (
                    m["settings"].get("reference", ref),
                    tuple(m["window"]),
                    len(rows),
                    tuple(sorted(a["devices"])),
                )
            )
            first, last = m["window"]
            logged = {
                row["iteration"]: {
                    key: row[key] for key in ("step_ms", "line", "logged_at") if key in row
                }
                for row in rows
                if first <= row["iteration"] <= last
            }
            pair.append(dict(id=ref, arm=arm, ms=m["value"], attempt=run, logged=logged))
        observations.append(pair)
    if len(common) != 1:
        raise ValueError("different numerical controls, windows, durations or devices")
    result = dict(order_check=pair_order(groups, submitted), **pairs.summarize(observations))
    if control_request:
        result.update(control_request=control_request, control_checks=verified_against_control)
    result["initial_identity"] = initial
    result["throughput_scope"] = (
        "吞吐变化按步时比折算，假设工作量相同。初态仅核对标识，"
        "覆盖声明及计数不能证明整模型初态等价。"
    )
    control, _, _, _ = common.pop()
    result["device_scope"] = comparison_devices(replay.store, performance_runs, control)
    if not result["device_scope"]["control_matches_devices"]:
        result["warnings"] = [CONTROL_DEVICE_NOTE]
    chronological = sorted(submitted, key=submitted.get)
    result["selected_submission_order"] = chronological
    result["groups_in_submission_order"] = (
        chronological == list(submitted) if len(set(submitted.values())) == len(submitted) else None
    )
    result["order_scope"] = (
        "按所选作业的提交时间排列，未包含其他作业。分组由调用者指定，"
        "无法据此证明连续交替、独立复跑或排除顺序影响。"
    )
    if diagnostic_only:
        result.update(
            diagnostic_only=True,
            note="按指定分组核对日志，不登记正式比较。未核实的附件不等于发生变化，摘要相同也不能证明覆盖完整。",
            binding_checks=checks,
        )
    for index, scope in enumerate(_pair_bindings(replay.store, observations)):
        a, b = (row["logged"] for row in sorted(observations[index], key=lambda r: r["arm"]))
        scope["window_rows"] = [
            dict(iteration=i, A=a[i], B=b[i], a_minus_b_ms=a[i]["step_ms"] - b[i]["step_ms"])
            for i in sorted(a.keys() & b.keys())
        ]
        result["pairs"][index].update(scope)
    if printed_only:
        result["printed_only"] = printed_only
    return result


def _hours(attempts):
    """Keep an entirely unknown span distinct from a measured zero."""
    if not attempts:
        return dict(device_hours=None, known_device_hours=None, incomplete=[])
    usage = times.summarize(attempts)
    known = len(attempts) > len(usage["incomplete"])
    return dict(
        device_hours=usage["total_device_hours"],
        known_device_hours=usage["known_device_ns"] / 3_600_000_000_000 if known else None,
        incomplete=usage["incomplete"],
    )


def pair_order(groups, submitted):
    """Describe the caller's actual pairs. Never rematch overlapping or interleaved groups."""
    if len(set(submitted.values())) != len(submitted):
        return dict(status="ambiguous", orders=None)
    ordered = sorted(groups, key=lambda pair: submitted[pair[0][0]])
    labels = ["".join(arm for _, arm in pair) for pair in ordered]
    if any(submitted[a[-1][0]] >= submitted[b[0][0]] for a, b in zip(ordered, ordered[1:])):
        status = "interleaved"
    elif set(labels) == {"AB", "BA"}:
        status = "both_orders"
    else:
        status = "single_order"
    return dict(status=status, orders=labels)


def _diagnostic_pairs(rt, replay, heads, verified, registered):
    """Replay the investigator's successful read-only queries, without changing pairing."""
    selected = {}
    for row in heads:
        if row["ref"].startswith("report/measurements@") and row["author"] == "runtime":
            for query in row["data"].get("pair_requests", []):
                selected[records.encode(query)] = query
    selected.update(getattr(rt.workflow, "pair_requests", {}))
    if not selected:
        return []
    formal = {item["ref"] for item in registered}
    for row in heads:
        if row["ref"] in formal:
            raw = row["data"]
            key = records.encode(
                dict(groups=raw["groups"], control_request=raw.get("control_request"))
            )
            selected.pop(key, None)
    diagnostics = []
    for query in selected.values():
        groups, control = query["groups"], query["control_request"]
        members = {ref for group in groups for ref, _ in group}
        if control:
            members.add(control["reference"])
        if not members <= verified.keys():
            continue  # Never silently substitute a revised measurement.
        try:
            result = paired(replay, groups, diagnostic_only=True, control_request=control)
        except (ValueError, TypeError, OSError, KeyError, OverflowError, RuntimeError) as exc:
            result = dict(diagnostic_only=True, unavailable=str(exc)[:180])
        diagnostics.append(dict(request=query, **result))
    return diagnostics


def snapshot(rt, replay, strict=False):
    heads = rt.store.heads("main")
    current = {h["ref"].split("@")[0]: h["ref"] for h in heads}
    verified, runs, costs, comparisons = {}, [], [], []
    by_devices = {}
    sources = [
        v for k, v in current.items() if k.startswith(("attempt/", "settled/", "measurement/"))
    ]
    for name, ref in current.items():
        if name.startswith("measurement/"):
            data, _ = replay.verify(ref)
            verified[ref] = data
    measured = {v["attempt"] for v in verified.values()}
    missing = []
    for name, ref in current.items():
        if name.startswith("comparison/"):
            item = rt.store.lookup(ref)["data"]
            groups = item["groups"]
            request = item.get("control_request")
            members = [r for g in groups for r, _ in g]
            if request:
                members.append(request["reference"])
            if any(current.get(r.partition("@")[0]) != r for r in members):
                continue
            comparisons.append(
                dict(
                    ref=ref,
                    **paired(
                        replay,
                        groups,
                        control_request=request,
                        require_declared_initial=requires_declared_initial(rt),
                    ),
                )
            )
            sources.append(ref)
        if not name.startswith("attempt/"):
            continue
        run = name.partition("/")[2]
        a = rt.store.lookup(ref)["data"]
        purpose = a.get("purpose", "training")
        historical = {}
        if f"settled/{run}" not in current:
            if strict:
                raise ValueError(f"unsettled {run}, verify endpoint receipts or report blocked")
            receipts = {}
            status = "待核实"
        else:
            try:
                a, end = terminal(rt.store, run)
            except ValueError:
                # Historical reconstructions remain discoverable, never billable.
                # Re-raise any failure not explained by the original, unchanged record.
                settled = current[f"settled/{run}"]
                saved = rt.store.lookup(settled)["data"]["receipts"]
                issues = unverified_native_receipts(rt.store.root, run, a, saved)
                if not issues:
                    raise
                historical = dict(
                    settled=settled,
                    recorded_exits={node: v["exit_code"] for node, v in saved.items()},
                    unverified_endpoints=issues,
                )
                receipts = {}
                status = "未核实（仅有账本记录，不能确认整组终态，不计设备小时）"
            else:
                receipts = end["data"]["receipts"]
                failed = any(r["exit_code"] for r in receipts.values())
                status = "失败" if failed else "已退出"
                if run in measured:
                    status = "已测量"
                elif not failed and purpose == "training":
                    missing.append(run)
        runs.append(
            dict(
                id=run,
                owner=a.get("owner"),
                purpose=purpose,
                status=status,
                **historical,
                exits={node: v["exit_code"] for node, v in receipts.items()},
                endpoint_receipt_times={
                    node: {k: v.get(k) for k in ("host", "submitted_ns", "finished_ns")}
                    for node, v in receipts.items()
                },
            )
        )
        nodes = {}
        for node in a["endpoints"]:
            rec = receipts.get(node, {})
            nodes[node] = dict(
                start_ns=rec.get("submitted_ns"),
                end_ns=rec.get("finished_ns"),
                exit_code=rec.get("exit_code"),
            )
        cost = dict(id=run, device_count=len(a["devices"]), nodes=nodes)
        costs.append(cost)
        by_devices.setdefault(tuple(sorted(a["devices"])), []).append(cost)
    if strict and missing:
        raise ValueError(
            f"{', '.join(sorted(missing))} requires measure(action='training') or report blocked. "
            f"共 {len(missing)} 次成功退出的训练未登记。按各自窗口复核；"
            "可用 report(action='audit', settings_from='measurement/id@版本') 只读排查。"
        )
    device_groups = []
    for devices, attempts in by_devices.items():
        device_groups.append(
            dict(
                devices=list(devices),
                attempts=[row["id"] for row in attempts],
                **_hours(attempts),
            )
        )
    extra = {}
    if missing:
        extra["unmeasured_training"] = sorted(missing)
    if getattr(rt, "workflow", None):
        if checked := _diagnostic_pairs(rt, replay, heads, verified, comparisons):
            extra["diagnostic_pairs"] = checked
    if rule := getattr(getattr(rt, "workflow", None), "screen_rule", None):
        from . import screening

        extra["same_group_checks"] = screening.inspect(rt.store, heads, rule, replay=replay)
        extra["requested_checks"] = screening.recheck_queries(rt.workflow, replay, verified, heads)
        declarations = []
        for row in heads:
            if not row["ref"].startswith("baseline/") or row["author"] != "main":
                continue
            sources.append(row["ref"])
            linked = [source for source in objects.inputs(row) if source in verified]
            reference = row["data"].get("reference")
            declarations.append(
                dict(
                    ref=row["ref"],
                    measurements=linked,
                    reference=reference if reference in linked else None,
                )
            )
        extra["baseline_declarations"] = declarations
    return dict(
        **extra,
        sources=sources,
        device_groups=device_groups,
        measurements=verified,
        scopes={ref: measurement_scope(data) for ref, data in verified.items()},
        runs=runs,
        comparisons=comparisons,
        **_hours(costs),
    )


def audit(rt, settings_from):
    """Try one explicit extraction protocol against missing registrations, without writing."""
    if rt.actor != "main":
        raise ValueError("coordinator only")
    replay = Replay(rt.store)
    template, _ = replay.verify(settings_from)
    settings = {
        k: v for k, v in template["settings"].items() if k not in ("reference", "atol", "rtol")
    }
    data = snapshot(rt, replay)
    checks = {}
    for run in data.get("unmeasured_training", []):
        try:
            result, _ = replay.compute(run, settings)
        except (ValueError, TypeError, OSError, KeyError, OverflowError, RuntimeError) as exc:
            checks[run] = dict(parsed=False, error=str(exc)[:240])
        else:
            checks[run] = dict(parsed=True, workload_complete=result["workload_complete"])
    return dict(
        diagnostic_only=True,
        settings_from=settings_from,
        settings=settings,
        unmeasured_training=checks,
        scope="仅按所选解析参数检查缺测作业。未写入测量或校验数值等价。不同窗口需分别复核。",
    )


def draft_references(store):
    """Read the optional local report draft only. Never use it as measurement evidence."""
    from .endpoints import workspace_file

    try:
        draft = workspace_file(store.root, "delivery/REPORT.md")
        refs = set()
        with draft.open(encoding="utf-8") as stream:
            for line in stream:
                refs.update(objects.result_mentions(line))
        if not refs:
            return {}
        current, _ = store.delivery_index("main", "main")
        missing = objects.unregistered_results(refs, current)
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        return {}
    if not missing:
        return {}
    return dict(
        draft_check=dict(
            path="delivery/REPORT.md",
            unregistered=missing,
            scope="当前账本未登记这些版本。若是计划请标注待验证，实测结论请核对原始回执。此提示不校验正文数字，也不更改草稿。",
        )
    )


def publish(rt, strict=False):
    if rt.actor != "main":
        raise ValueError("coordinator only")
    with rt.store.connection() as db:
        revision = records.revision(db)
    data = snapshot(rt, Replay(rt.store), strict)
    markdown = renderer.render(data)
    target = rt.store.root / "delivery"
    if target.is_symlink():
        raise ValueError("invalid delivery path")
    target.mkdir(mode=0o700, exist_ok=True)
    digest = hashlib.sha256(records.encode(data).encode()).hexdigest()

    def check_snapshot(db):
        if db.execute(
            "SELECT 1 FROM records WHERE revision>? AND kind IN ('attempt','settled','measurement','comparison','baseline')",
            (revision,),
        ).fetchone():
            raise ValueError("evidence changed during verification, regenerate report")

    with tempfile.TemporaryDirectory(dir=target) as tmp:
        for name, payload in [
            ("measurements.json", records.encode(data)),
            ("measurements.md", markdown),
        ]:
            file = Path(tmp) / name
            file.write_text(payload, encoding="utf-8")
        history = rt.store.history("report/measurements")
        ref = rt.store.record(
            "runtime",
            "report",
            "measurements",
            {
                "path": "delivery/measurements.md",
                "snapshot_sha256": digest,
                "markdown_sha256": hashlib.sha256(markdown.encode()).hexdigest(),
                **(
                    {"pair_requests": [item["request"] for item in data["diagnostic_pairs"]]}
                    if data.get("diagnostic_pairs")
                    else {}
                ),
                **(
                    {"window_requests": [item["request"] for item in data["requested_checks"]]}
                    if data.get("requested_checks")
                    else {}
                ),
            },
            expected=len(history),
            sources=data["sources"],
            before=check_snapshot,
        )
        for file in Path(tmp).iterdir():
            file.replace(target / file.name)
    return dict(
        ref=ref,
        unmeasured_training=data.get("unmeasured_training", []),
        markdown=markdown,
        path=str(target / "measurements.md"),
        snapshot_sha256=digest,
        **draft_references(rt.store),
    )


def cited_order_note(rt, text):
    """Surface typed submission order for explicit comparison citations. Do not parse claims."""
    if not isinstance(text, str) or not re.search(r"(?<![A-Za-z])(?:AB|BA)(?![A-Za-z])", text):
        return ""
    cited = dict.fromkeys(re.findall(r"comparison/[\w.-]+@[1-9]\d*", text))
    if not cited or rt.actor != "main" or not rt.store.path.is_file():
        return ""
    try:
        visible = {row["ref"]: row["data"] for row in rt.store.heads("main") if row["ref"] in cited}
    except (OSError, ValueError, sqlite3.Error):
        return ""
    lines = []
    for ref in cited:
        order = visible.get(ref, {}).get("order_check")
        if not isinstance(order, dict):
            continue
        labels = order.get("orders")
        if (
            order.get("status") in ("single_order", "both_orders")
            and isinstance(labels, list)
            and labels
            and all(x in ("AB", "BA") for x in labels)
        ):
            lines.append(f"{ref} {' / '.join(labels)}")
        else:
            lines.append(f"{ref} 顺序待核")
    if not lines:
        return ""
    return (
        "账本提交顺序为 "
        + "，".join(lines)
        + "。按各组登记的 A、B 标签核对，重复同一顺序不能证明做过反向对照。"
    )


def _draft_note(check):
    # The kernel prints only the finish summary. Keep unverified citations out
    # of the generated evidence, but don't discard the draft check on exit.
    if not (missing := check.get("draft_check", {}).get("unregistered")):
        return ""
    refs = "、".join(f"`{ref}`" for ref in missing[:4] if len(ref) <= 160)
    examples = f"（{refs}）" if refs else ""
    return (
        f"\n\ndelivery/REPORT.md 引用了 {len(missing)} 个本轮账本未登记的结果版本{examples}。"
        "这些引用不能作为实测依据。"
    )


def _summary_figures(summary):
    """Locate the same prohibited figures, including the full number in unit matches."""
    pattern = (
        r"(?i)(?<!\d)\d+(?:\.\d+)?\s*(?:%|％|ms\b|秒|毫秒|tflops|tokens?\s*/|GiB|MiB|GB)"
        r"|(?:loss|mfu|吞吐|步时|提速|加速)[^\n\d]{0,10}\d+(?:\.\d+)?"
    )
    return [f"[{m.start()}:{m.end()}] {m.group()!r}" for m in re.finditer(pattern, summary)]


def finish(rt, outcome, summary):
    if outcome != "complete":
        note = cited_order_note(rt, summary)
        return (summary + "\n\n" + note if note else summary) + _draft_note(
            draft_references(rt.store)
        )
    if figures := _summary_figures(summary):
        raise ValueError(
            "Use qualitative conclusions and IDs. "
            "summary 仅写结论和证据版本。实测值由报告生成，带单位的假设和估算放在研究记录里。"
            "本次命中的字符区间 " + "、".join(figures)
        )
    if not any(
        h["ref"].startswith(("attempt/", "measurement/", "comparison/"))
        for h in rt.store.heads("main")
    ):
        return summary + "\n\n本轮没有已登记的训练测量。" + _draft_note(draft_references(rt.store))
    report = publish(rt, strict=True)
    return summary + "\n\n" + report["markdown"] + "\n" + report["path"] + _draft_note(report)
