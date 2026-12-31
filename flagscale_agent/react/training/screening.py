"""Task-requested, same-device diagnostic cross-checks. Never rank or freeze layouts."""

from __future__ import annotations

import math
import re
from collections import defaultdict

from .measurements import Replay
from .store import device_group, measurement_devices, objects

_REQUEST = re.compile(
    r"启用同组初筛复核，计时第 ([1-9][0-9]*) 至 ([1-9][0-9]*) 步，"
    r"逐步损失绝对容差 ([0-9]+(?:\.[0-9]+)?)、相对容差 ([0-9]+(?:\.[0-9]+)?)。"
)


def request(lines):
    lines = list(lines)
    matches = [m.groups() for line in lines if (m := _REQUEST.fullmatch(line))]
    if len(matches) != 1 or any(len(v) > 32 for v in matches[0]):
        return None
    start, end, absolute, relative = matches[0]
    if int(start) > int(end) or not all(math.isfinite(float(v)) for v in (absolute, relative)):
        return None
    rule = dict(window=[int(start), int(end)], atol=float(absolute), rtol=float(relative))
    if "同组初筛与正式配对要求双方都声明完整的模型初态覆盖。" in lines:
        rule["require_declared_initial"] = True
    return rule


def registration(run, facts, rule):
    """A suggested write for a matching short run, never a measurement or a grade."""
    end = rule["window"][-1]
    counts = facts.get("printed_train_iters", {})
    if not counts or any(entry.get("value") != end for entry in counts.values()):
        return None
    # The argument table and the iteration log can be on different hosts.
    headers = {
        node: header
        for node, progress in facts.get("reported_progress", {}).items()
        if (header := progress.get("last_iteration_header"))
    }
    if len(headers) != 1:
        return None
    node, header = next(iter(headers.items()))
    if header.get("iteration") != end:
        return None
    return dict(
        proposed_write=dict(
            tool="measure",
            action="training",
            experiment=run,
            endpoint=node,
            adapter="megatron",
            total=end,
            window=rule["window"],
        ),
        final_header_line=header["line"],
        **({"formula_inputs": facts["formula_inputs"]} if "formula_inputs" in facts else {}),
        scope="仅核对打印步数、日志端与任务窗口。尚未登记测量。核对更新、初态和工作量后选择参照与补充参数。",
    )


def _groups(rows, final_step, *, require_declared_initial=False):
    """One representative per attempt, even when multiple windows were published."""
    by_key = {r["ref"].partition("@")[0]: r for r in rows}
    groups = defaultdict(dict)
    for row in sorted(rows, key=lambda r: r["revision"]):
        if not row["ref"].startswith("measurement/"):
            continue
        data = row["data"]
        run = data.get("attempt")
        settings = data.get("settings", {})
        total = settings.get("total")
        if type(total) is not int or total < final_step or not isinstance(run, str):
            continue
        attempt = by_key.get("attempt/" + run)
        group = device_group(measurement_devices(row, attempt))
        if not group or not attempt["data"].get("jobs"):
            continue
        terminal = by_key.get("settled/" + run)
        if (
            not terminal
            or data.get("settled") != terminal["ref"]
            or terminal["ref"] not in objects.inputs(row)
        ):
            continue
        independent = not settings.get("reference")
        existing = groups[group].get(run)
        if not existing or (independent and not existing["independent"]):
            evidence = data.get("evidence", {})
            missing = set(evidence.get("missing", []))
            missing.update(evidence.get("reference_missing", []))
            scope = evidence.get("initial_identity", {}).get("scope")
            if scope in {"sampled", "partial"} or (
                require_declared_initial and scope != "full_declared"
            ):
                missing.add("initial_identity_coverage")
            groups[group][run] = dict(
                ref=row["ref"],
                total=total,
                missing=sorted(missing),
                complete=data.get("workload_complete") is True and not missing,
                independent=independent,
                revision=attempt["revision"],
                linked_forecast=any(x.startswith("prediction/") for x in objects.inputs(attempt)),
            )
    return groups


def inspect(store, rows, rule, *, replay=None, guard=None, changed=None):
    """Re-read evidence. A comparison operand is never a selected performance baseline."""
    from .native import _common_window

    replay = replay or Replay(store)
    checks = []
    groups = _groups(
        rows,
        rule["window"][1],
        require_declared_initial=rule.get("require_declared_initial", False),
    )
    for group, attempts in groups.items():
        jobs = sorted(attempts.values(), key=lambda j: (-j["total"], j["revision"]))
        # A partial capture cannot qualify comparisons of later complete captures.
        # Prefer coverage, then length, then submission order, never speed.
        independent = [j for j in jobs if j["independent"]]
        reference = next((j for j in independent if j["complete"]), None)
        if not reference and independent:
            reference = independent[0]
        if not reference or len(jobs) == 1:
            if changed is None or any(j["ref"] in changed for j in jobs):
                checks.append(
                    dict(
                        device_group=group,
                        measurements=[j["ref"] for j in jobs],
                        incomplete_fields={j["ref"]: j["missing"] for j in jobs if j["missing"]},
                        scope="没有可复核的同组对照。可核验单个布局作为起点，不能据此比较优劣。",
                        status="no_independent_reference" if not reference else "one_run_only",
                    )
                )
            continue
        for other in jobs:
            if other is reference:
                continue
            ref, trial = reference["ref"], other["ref"]
            if changed is not None and not changed.intersection((ref, trial)):
                continue
            item = dict(
                device_group=group,
                reference=ref,
                observed=trial,
                observed_prediction_linked=other["linked_forecast"],
                missing=sorted(set(reference["missing"] + other["missing"])),
            )
            checks.append(item)
            try:
                if reference["total"] < other["total"]:
                    raise ValueError("independent reference too short")
                observed, _ = replay.verify(trial)
                args = dict(
                    observed=trial,
                    reference=ref,
                    **{k: rule[k] for k in ("window", "atol", "rtol")},
                )
                report = _common_window(replay, observed, args)
            except (KeyError, TypeError, ValueError, OSError, OverflowError, RuntimeError) as e:
                item.update(status="unverified", reason=str(e)[:180])
                continue
            report.update(
                same_declared_devices=True,
                reference_device_group=group,
                observed_device_group=group,
            )
            if guard:
                guard.note_diagnostic(report, args)
            scope = report["scope"]
            missing = sorted(
                set(
                    scope.get("missing", [])
                    + scope.get("reference_missing", [])
                    + [s for s in item["missing"] if s == "initial_identity_coverage"]
                )
            )
            item.update(
                **error_bounds(report["numerical"]),
                compared_steps=scope["compared_steps"],
                mismatched_fields=scope["mismatched_fields"],
                out_of_tolerance_steps=[
                    u["iteration"]
                    for u in report["numerical"]["updates"]
                    if not u["within_tolerance"]
                ],
                initial_identity=scope["initial_identity"],
                missing=missing,
            )
            if scope["failed_steps"]:
                item["status"] = "mismatch"
            elif (
                missing
                or not scope["workload_complete"]
                or not scope["initial_id_compared"]
                or scope["initial_identity"].get("diagnostic_only")
                or not scope.get("all_updates_reported")
            ):
                item["status"] = "incomplete"
            else:
                item["status"] = "recorded_fields_match"
    return dict(
        diagnostic_only=True,
        **rule,
        checks=checks,
        scope="按声明设备集合复算。独立算术参照优先工作量字段齐全，再按覆盖步数和提交先后。"
        "mismatch 或证据缺口不能用于同条件收益。记录字段相符仍需核实布局、实现、初态覆盖与实际设备。复核本身不选择基线。",
    )


def error_bounds(numerical):
    updates = numerical["updates"]
    maximum = numerical["max_error"]
    return dict(
        max_error=maximum,
        worst_steps=[
            u["iteration"] for u in updates if maximum is not None and u["error"] == maximum
        ],
    )


def recheck_queries(workflow, replay, verified, heads):
    """Recompute selected diagnostics from current inputs. Never promote them to scored pairs."""
    from .native import _common_window

    selected = {}
    for row in heads:
        if row["ref"].startswith("report/measurements@") and row["author"] == "runtime":
            for args in row["data"].get("window_requests", []):
                selected[tuple_request(args)] = args
    selected.update(getattr(workflow, "window_requests", {}))
    reports = []
    for args in selected.values():
        obs, ref = args["observed"], args["reference"]
        if obs not in verified or ref not in verified:
            continue
        item = dict(request=args, diagnostic_only=True)
        reports.append(item)
        try:
            result = _common_window(replay, verified[obs], args)
            scope = result["scope"]
            item.update(
                **error_bounds(result["numerical"]),
                compared_steps=scope["compared_steps"],
                failed_steps=scope["failed_steps"],
                mismatched_fields=scope["mismatched_fields"],
                workload_complete=scope["workload_complete"],
                status="recomputed",
            )
        except (ValueError, TypeError, OSError, KeyError, OverflowError, RuntimeError) as exc:
            item.update(status="unverified", reason=str(exc)[:180])
    return reports


def tuple_request(args):
    return args["observed"], args["reference"], tuple(args["window"]), args["atol"], args["rtol"]
