"""Only this module turns measured windows into comparable training results."""

from __future__ import annotations

import math
from statistics import mean, pstdev

from .environment import execution_spec, framework_adapter
from .state import digest
from .task import number, require

SHORT_RUNS = {"screen_reference", "screen", "trial", "profile", "baseline_tie"}


def _stage(order):
    """Tie-breaks are paired retests, but use the same work as the initial screen."""
    if isinstance(order, str):
        return order
    if order["kind"] == "retest" and order.get("purpose", "").split("/", 1)[0] == "baseline_tie":
        return "baseline_tie"
    return order["kind"]


def measurement_for(task, kind):
    """Resolve one update window for both launch and validation. Accept a kind or an order."""
    stage = _stage(kind)
    if stage == "smoke":
        return {"warmup_updates": 0, "timed_updates": task["measurement"].get("smoke_updates", 3)}
    measurement = task["measurement"]
    if stage in SHORT_RUNS:
        measurement = measurement.get("screen", measurement)
    return {k: measurement[k] for k in ("warmup_updates", "timed_updates")}


def _identity(task, order, receipt, reference):
    framework = framework_adapter(task)
    devices = receipt["devices"]
    require(
        isinstance(devices, list)
        and len(devices) == task["cluster"]["world_size"]
        and all(isinstance(d, str) and d.strip() for d in devices)
        and len(set(devices)) == len(devices),
        "missing_rank",
    )
    keys = ["workload_id", "devices", "environment", "initial_id"]
    keys.extend(framework.IDENTITY_FIELDS)
    for source in (task["cluster"], order):
        if "devices" in source:
            require(devices == source["devices"], "devices_mismatch")
    for key in keys:
        require(receipt.get(key), f"missing_identity_{key}")
        if reference is not None:
            require(receipt[key] == reference.get(key), f"{key}_mismatch")
    return {key: receipt[key] for key in keys}


def _reference_updates(task, stage, order, reference, count):
    if reference is None:
        if not execution_spec(task).simulated:
            require(stage in {"smoke", "screen_reference", "reference"}, "missing_reference")
        return None
    require(
        reference["status"] == "passed"
        and not reference.get("errors")
        and reference["profiler"] is False,
        "invalid_reference",
    )
    if order.get("reference"):
        require(reference["run_id"] == order["reference"], "reference_id_mismatch")
    if stage == "reference":
        # The trusted entry now generates the full numerical trace. Its shorter
        # run pins identity, but cannot certify a single formal measurement.
        return None
    require(len(reference["updates"]) >= count, "short_reference")
    if stage in {"retest", "reproduce"}:
        require(len(reference["updates"]) == count, "reference_length_mismatch")
    return reference["updates"]


def validate_run(task, plan, order, receipt, reference=None):
    """Validate raw evidence. A successful launch alone is never a timing result."""
    require(
        receipt["status"] == "passed" and not receipt.get("errors"),
        receipt.get("reason") or "launcher_failed",
    )
    for key, expected in (
        ("plan_id", plan["plan_id"]),
        ("run_id", order["run_id"]),
        ("workload_id", task["workload_id"]),
        ("config_id", plan["config_id"]),
    ):
        require(receipt[key] == expected, f"{key}_mismatch")
    framework = framework_adapter(task)
    stage = _stage(order)
    if framework.PROFILE_UPDATES or stage != "profile":
        identity = _identity(task, order, receipt, reference)
        require(digest(receipt["layout"]) == digest(plan["layout"]), "layout_not_applied")
        require(digest(receipt["edits"]) == digest(plan["edits"]), "change_not_applied")
    if stage == "profile":
        require(receipt["profiler"] is True, "profile_disabled")
        require(
            sorted(receipt["captured_ranks"]) == sorted(order["capture"]["global_ranks"]),
            "incomplete_capture",
        )
        require(receipt.get("trace"), "empty_trace")
        # Trace-only exports have no update rows. Other profiles must pass the same checks as a trial.
        if not framework.PROFILE_UPDATES:
            return {"trace": receipt["trace"]}
    else:
        require(receipt["profiler"] is False, "profiled_timing")
    world = task["cluster"]["world_size"]
    caps = task["cluster"]["capacity_gib"]
    observed = receipt.get("capacity_gib", caps)
    require(len(observed) == world, "missing_rank_capacity")
    caps = [min(c, number(v, "capacity", minimum=0.001)) for c, v in zip(caps, observed)]
    peaks = receipt["peak_gib"]
    require(len(peaks) == world, "missing_rank_peak")
    for rank, (p, c) in enumerate(zip(peaks, caps)):
        require(number(p, "peak", minimum=0.000001) <= c, f"oom_rank_{rank}")
    m = measurement_for(task, stage)
    n = m["warmup_updates"] + m["timed_updates"]
    updates = receipt["updates"]
    require(len(updates) == n, "incomplete_updates")
    targets = _reference_updates(task, stage, order, reference, n)
    gbs = task["update"]["global_batch_size"]
    errors = {}
    checks = task["numerics"]["checks"]
    if framework.MASK_ID:
        require(any(c["metric"] == "loss" for c in checks), "missing_loss_check")
    for i, row in enumerate(updates):
        require(
            row["iteration"] == i + 1 and row["samples"] == gbs and row["skipped"] is False,
            "update_progress_mismatch",
        )
        require(row["sample_id"], "missing_sample_identity")
        number(row["tokens"], "effective_tokens", integer=True, minimum=1)
        if framework.MASK_ID:
            require(row.get("mask_id"), "missing_mask_identity")
            require(row["tokens"] <= gbs * task["model"]["seq_length"], "invalid_effective_tokens")
        if framework.THROUGHPUT:
            number(row.get(framework.THROUGHPUT), framework.THROUGHPUT, minimum=0)
        if targets is not None:
            ref = targets[i]
            if framework.MASK_ID:
                require(row["mask_id"] == ref.get("mask_id"), "mask_id_mismatch")
            require(
                (row["sample_id"], row["tokens"]) == (ref["sample_id"], ref["tokens"]),
                "sample_sequence_mismatch",
            )
        for check in checks:
            metric = check["metric"]
            value = row[metric]
            require(type(value) in (float, int) and math.isfinite(value), f"nonfinite_{metric}")
            if targets is not None:
                target = ref[metric]
                require(type(target) in (float, int) and math.isfinite(target), "invalid_reference")
                delta = abs(value - target)
                errors[metric] = max(errors.get(metric, 0), delta)
                require(
                    delta <= check["atol"] + check["rtol"] * abs(target),
                    f"numerical_error_{metric}",
                )
    result = dict(
        peak_gib=peaks,
        capacity_gib=caps,
        headroom_gib=[c - p for c, p in zip(caps, peaks)],
        errors=errors,
    )
    if stage == "smoke":
        return result
    if stage == "profile":
        return dict(result, trace=receipt["trace"])
    start = m["warmup_updates"]
    win = receipt["window"]
    require(
        win["start"] == start + 1 and win["count"] == n - start and win["drained"] is True,
        "window_mismatch",
    )
    elapsed = number(win["elapsed_ms"], "elapsed_ms", minimum=0.000001)
    times = [number(u["step_ms"], "step_ms", minimum=0.000001) for u in updates[start:]]
    if framework.THROUGHPUT:
        throughput = mean(u[framework.THROUGHPUT] for u in updates[start:])
        peak = number(
            task["hardware"]["bf16_peak_tflops_per_device"], "BF16 peak per device", minimum=1e-9
        )
        result[framework.THROUGHPUT] = throughput
        result["mfu_pct"] = 100 * throughput / peak
    # Exclude elapsed time and layout: these may legitimately differ across arms.
    phase = "screen" if stage in SHORT_RUNS else "formal"
    workload = [(r["sample_id"], r["tokens"], r.get("mask_id")) for r in updates]
    comparison_id = digest([identity, phase, m, order.get("reference"), workload])
    return dict(
        **result,
        comparison_id=comparison_id,
        window=dict(phase=phase, start=start + 1, count=n - start, elapsed_ms=elapsed),
        mean_ms=elapsed / (n - start),
        within_run_sd_ms=pstdev(times),
        tokens_s=sum(u["tokens"] for u in updates[start:]) * 1000 / elapsed,
    )


def compare(pairs, measurement):
    """Pairs contain (control, candidate), even when the order was BA."""
    require(len(pairs) >= measurement["pairs"], "insufficient_pairs")
    run_ids = [run["run_id"] for pair in pairs for run in pair]
    require(len(set(run_ids)) == 2 * len(pairs), "duplicate_run")
    require(
        len({run.get("comparison_id") for pair in pairs for run in pair}) == 1,
        "incompatible_measurements",
    )
    for i, pair in enumerate(pairs):
        for arm, run in zip("AB", pair):
            require(
                run["valid"]
                and run["kind"] == "retest"
                and run["arm"] == arm
                and run["pair_index"] == i
                and run["series_id"] == pairs[0][0]["series_id"]
                and run["plan_id"] == pairs[0]["AB".index(arm)]["plan_id"],
                "invalid_pair",
            )
    a, b = ([p[j]["mean_ms"] for p in pairs] for j in (0, 1))
    threshold = max(measurement["min_delta_ms"], max(a) - min(a), max(b) - min(b))
    savings = [x - y for x, y in zip(a, b)]
    return dict(
        control=pairs[0][0]["plan_id"],
        candidate=pairs[0][1]["plan_id"],
        run_ids=run_ids,
        control_ms=a,
        candidate_ms=b,
        savings_ms=savings,
        noise_ms=threshold,
        stable=min(savings) > threshold,
        step_reduction=1 - mean(b) / mean(a),
        throughput_gain=mean(a) / mean(b) - 1,
    )


def related_predictions(child, predictions, opportunities):
    """Identify estimates to revisit without changing a prediction or its priority."""
    points = {p["opportunity_id"]: p for p in opportunities}

    def assumptions(opportunity_ids):
        keys = set()
        for oid in opportunity_ids:
            keys.add(("opportunity", oid))
            point = points.get(oid, {})
            # Event names are only unique within one recording.
            if point.get("evidence_run_id") and point.get("source"):
                keys.add(("event", point["evidence_run_id"], point["source"]))
            hypothesis = point.get("hypothesis")
            if isinstance(hypothesis, str) and hypothesis.strip():
                keys.add(("hypothesis", " ".join(hypothesis.split())))
        return keys

    tested = assumptions(child["opportunities"])
    related = []
    latest = {row["plan_id"]: row for row in predictions}
    for pid, row in latest.items():
        if pid == child["plan_id"]:
            continue
        shared = tested & assumptions(row.get("opportunities", []))
        if shared:
            related.append(dict(plan_id=pid, revision=row.get("revision"), shared=sorted(shared)))
    return related
