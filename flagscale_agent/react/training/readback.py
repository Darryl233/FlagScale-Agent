"""One passive look-up on the next native training attempt on the same devices.

Read only existing evidence, without adding instrumentation, shell commands,
watchdogs, steering messages or measurement claims.
"""

from __future__ import annotations

import hashlib

from . import diagnostics as diag
from .store import device_group, objects, short_key


def validate(spec, sources, store):
    if not isinstance(spec, dict):
        raise ValueError("observe_next expects one object")
    source = spec.get("after")
    if not (
        isinstance(source, str)
        and source.startswith("attempt/")
        and source.endswith("@1")
        and source in sources
    ):
        raise ValueError("observe_next.after must be an attempt/id@1 listed in sources")
    original = store.lookup(source)["data"]
    node = spec.get("endpoint")
    group = device_group(original.get("devices"))
    if not group or not isinstance(node, str) or node not in (original.get("jobs") or {}):
        raise ValueError("observe_next needs native devices and an original endpoint")
    if type(spec.get("iteration")) is not int or spec["iteration"] <= 0:
        raise ValueError("observe_next.iteration must be a positive printed label")
    fields = spec.keys() - {"after", "endpoint", "iteration"}
    if fields == {"printed"} and spec["printed"] in (
        "step_ms",
        "consumed",
        "samples",
        "loss",
        "grad_norm",
        "nan",
        "skips",
    ):
        return group
    if fields == {"timer"} and isinstance(spec["timer"], str) and spec["timer"].strip():
        return group
    if (
        fields == {"memory_tag", "rank"}
        and isinstance(spec["memory_tag"], str)
        and spec["memory_tag"].strip()
        and type(spec["rank"]) is int
        and spec["rank"] >= 0
    ):
        return group
    raise ValueError("observe_next expects printed, timer, or memory_tag plus rank")


def read(store, spec, target):
    """Check the exact receipt and command, then hash the stream being parsed."""
    name = target.split("/")[1].split("@")[0]
    attempt, settled = diag.terminal(store, name)
    if settled["ref"] != target:
        raise ValueError("settlement was revised")
    node, label = spec["endpoint"], spec["iteration"]
    receipt = settled["data"]["receipts"].get(node)
    if not receipt:
        return dict(status="uncovered", reason="endpoint absent")
    path = diag._verified_log_path(store, attempt, node, receipt)
    result = dict(endpoint=node, iteration=label, exit_code=receipt["exit_code"])
    ambiguous = False
    with path.open("rb") as stream:
        if "timer" in spec:
            key = spec["timer"]
            table = diag.timers.scan(stream, [label, label], [key])
            digest = table["sha256"]
            items = [t["timers"][key] for t in table["tables"] if key in t["timers"]]
            result.update(timer=key, scope="printed_max_across_ranks")
            ambiguous = bool(items) and not table["complete_iteration_headers"]
        elif "memory_tag" in spec:
            table = diag.memory.scan(stream)
            digest = table["sha256"]
            items = [
                {key: r[key] for key in ("line", "bytes", "ordinal") if key in r}
                for r in table["samples"]
                if r.get("step") == label
                and r["tag"] == spec["memory_tag"]
                and r["rank"] == spec["rank"]
            ]
            result.update(
                memory_tag=spec["memory_tag"], rank=spec["rank"], scope="reported_step_and_rank"
            )
            if table["invalid_marker_lines"]:
                raise ValueError("invalid memory marker")
        else:
            key = spec["printed"]
            h = hashlib.sha256()
            items = []
            for line, raw in enumerate(stream, 1):
                h.update(raw)
                if b"elapsed time per iteration (ms)" not in raw:
                    continue
                row = next(diag.steps.extract([raw.decode()]), None)
                if row and row["iteration"] == label:
                    items.append(dict(line=line, value=row.get(key), skipped=row.get("skipped")))
            digest = h.hexdigest()
            result.update(printed=key, scope="printed_interval")
    if digest != receipt.get("output_sha256"):
        raise ValueError("log digest changed")
    result["output_sha256"] = digest
    if ambiguous or len(items) > 1:
        return dict(result, status="ambiguous", reason="label or sample not unique")
    if not items or items[0].get("value", True) is None:
        return dict(result, status="uncovered", reason="requested field not found")
    return dict(result, status="observed", **items[0])


def pending(store, rows):
    """No inferred association by job name, nearby time, implementation or prose."""
    if not any(r["data"].get("observe_next") for r in rows):
        return
    ordered = sorted(rows, key=lambda r: r["revision"])
    latest = {r["ref"].partition("@")[0]: r for r in ordered}
    first = {r["ref"]: r["revision"] for r in ordered}
    finished = {
        r["ref"] for r in rows if r["author"] == "runtime" and r["ref"].startswith("readback/")
    }
    disabled = {
        ref
        for r in rows
        if r["author"] == "main" and r["ref"].startswith(("question/", "evidence/"))
        for ref in objects.inputs(r)
        if ref == r["data"].get("cancel_readback")
    }
    for row in ordered:
        ref = row["ref"]
        if (
            ref in disabled
            or not ref.startswith(("point/", "question/", "evidence/"))
            or latest[ref.partition("@")[0]]["ref"] != ref
        ):
            continue
        spec = row["data"].get("observe_next")
        if not spec:
            continue
        try:
            group = validate(spec, objects.inputs(row), store)
            after = first[spec["after"]]
        except (KeyError, ValueError, TypeError):
            continue  # Unvalidated external notes are not instructions.
        for job in ordered:
            data = job["data"]
            if (
                job["revision"] <= after
                or not job["ref"].startswith("attempt/")
                or not data.get("jobs")
                or data.get("purpose", "training") != "training"
                or device_group(data.get("devices")) != group
            ):
                continue
            # An already running experiment is eligible. It cannot have been
            # launched in response to this request. Never imply adoption.
            original = job["ref"].replace("attempt/", "settled/", 1)
            if original in first and first[original] <= row["revision"]:
                continue
            receipt = latest.get(original.partition("@")[0])
            if not receipt or receipt["author"] != "observer":
                yield ref, spec, job["ref"], None
                break
            settled = receipt["ref"]
            if f"readback/{short_key([ref, settled])}@1" not in finished:
                yield ref, spec, job["ref"], settled
            break
        else:
            yield ref, spec, None, None


def collect(store, rows):
    created = []
    for ref, spec, attempt, settled in pending(store, rows):
        if not settled:
            continue
        try:
            fact = read(store, spec, settled)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            fact = dict(status="unverified", reason=str(exc)[:180])
        key = short_key([ref, settled])
        submitted_before_request = next(r["revision"] for r in rows if r["ref"] == attempt) < next(
            r["revision"] for r in rows if r["ref"] == ref
        )
        fact["submitted_before_request"] = submitted_before_request
        created.append(
            store.record(
                "runtime",
                "readback",
                key,
                dict(diagnostic_only=True, **fact),
                sources=[ref, attempt, settled],
                write_id="readback:" + key,
            )
        )
    return created
