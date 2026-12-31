"""Join explicit training observations to iteration rows without inferring identities.

Quick start
emit(kind, **fields) emits one marker. For BatchCapture call emit_batch(cap) once after timing.
Each endpoint reports emit("implementation", digest=identity["digest"]) once. Use
implementation_identity.manifest for code and effective settings. Keep job names separate.
Optionally emit("initial_identity", initial_id=..., scope="sampled", method=..., phase=...)
once per run, in addition to the same initial_id on every update.
For an independently observed single global loss, one reporter can also call
emit("update_loss", iteration=i, reduction="global", loss_steps=1,
     reported_tokens=actual_global_denominator, value=global_step_loss).
Requires a confirmed update and matching denominator on every step of both runs.
For a global *sum* and token count, collector = UpdateLossCapture() on one reporter.
collector.add(iteration, global_sum, global_count) freezes scalars without calling item().
After timing: for event in collector.events(): emit(**event). Do not also emit update_loss.
log_span counters must reflect accumulator resets, not print frequency. Omit if unknown.
Emit time_steps and loss_steps for the printed line in a separate log_span marker.
An aggregate timer is usable only outside the requested window. An aggregate printed loss
requires separate global update_loss on every step, including warmup.
"""

import json
import math
import sys
from decimal import Decimal, DecimalException

IDENTITY = ("sample_id", "mask_id", "loss_mask_id", "initial_id")
EQUAL = ("samples", "consumed", "positions", "tokens", "reported_tokens", *IDENTITY, "updated")
LOSS_FIELDS = {
    "kind",
    "iteration",
    "reduction",
    "loss_steps",
    "reported_tokens",
    "value",
    "endpoint",
}


def emit(kind, **fields):
    """Call on the endpoint after observing an actual update, implementation or peak."""
    payload = json.dumps(dict(kind=kind, **fields), separators=(",", ":"), allow_nan=False)
    # Keep the newline in the same write when processes share an output pipe.
    sys.stdout.write("TRAINING_RSI " + payload + "\n")
    sys.stdout.flush()


def emit_batch(capture):
    """Emit official events only after full materialization. Preserve validation errors."""
    try:
        events = capture.events()
    except Exception:
        # A failed next forward must not erase earlier local finish evidence.
        # Use a separate diagnostic channel that cannot satisfy measure.training.
        try:
            for fields in capture.local_finishes():
                payload = json.dumps(fields, separators=(",", ":"), allow_nan=False)
                sys.stdout.write("TRAINING_RSI_LOCAL " + payload + "\n")
                sys.stdout.flush()
        except Exception:
            # Device failure, interpreter shutdown or a closed pipe can also
            # break the fallback. Never mask the original exception.
            pass
        raise
    for event in events:
        emit(**event)


class UpdateLossCapture:
    """Buffer single-update, globally reduced sums and counts on one reporter.

    No collective, device selection, host read, logging cadence or inference of
    reduction scope. The caller must observe the actual sum and denominator.
    """

    def __init__(self):
        self._pairs = {}

    @staticmethod
    def _snapshot(value):
        if type(value) in (float, int):
            return value
        if not callable(getattr(value, "numel", None)) or value.numel() != 1:
            raise ValueError("expected a single scalar")
        return value.detach().clone()

    def add(self, iteration, global_sum, global_count):
        if type(iteration) is not int or iteration < 1 or iteration in self._pairs:
            raise ValueError("invalid or duplicate loss iteration")
        self._pairs[iteration] = self._snapshot(global_sum), self._snapshot(global_count)

    def events(self):
        """Convert to host values and validate all pairs before returning any marker."""
        rows = []
        for step, pair in sorted(self._pairs.items()):
            total, count = (
                value if type(value) in (float, int) else value.item() for value in pair
            )
            if (
                type(count) not in (float, int)
                or not math.isfinite(count)
                or count <= 0
                or count != int(count)
            ):
                raise ValueError(f"iteration {step}: expected an exact positive global token count")
            if (
                type(total) not in (float, int)
                or not math.isfinite(total)
                or not math.isfinite(total / count)
            ):
                raise ValueError(f"iteration {step}: expected a finite global loss sum")
            rows.append(
                dict(
                    kind="update_loss",
                    iteration=step,
                    reduction="global",
                    loss_steps=1,
                    reported_tokens=int(count),
                    value=total / count,
                )
            )
        return rows


def agrees_with_print(row, value, loss_tokens):
    """Two single-step observations must agree up to rounding in the log format."""
    token = (loss_tokens or {}).get(row.get("line"))
    if token is None:
        return row["loss"] == value
    try:
        displayed = Decimal(token)
        half_unit = Decimal((0, (5,), displayed.as_tuple().exponent - 1))
        return abs(Decimal(str(value)) - displayed) <= half_unit
    except (DecimalException, ValueError):
        return False


def reject_inline_observations(row):
    if "initial_scope" in row or "initial_identity" in row:
        raise ValueError("use one separate initial_identity marker for the run")
    if "log_span" in row or "time_steps" in row or "loss_steps" in row:
        raise ValueError("use a separate log_span marker for time_steps and loss_steps")


def _initial_identity(event, rows):
    """Bind a collector's coverage statement to observed IDs without filling any in."""
    fields = ("initial_id", "method", "phase", "inventory_id", "observed_numel", "total_numel")
    if event.keys() - set(fields) - {"kind", "endpoint", "scope"}:
        raise ValueError("unexpected initial_identity field")
    for key in ("initial_id", "method", "phase", "inventory_id"):
        if key == "inventory_id" and key not in event:
            continue
        if not isinstance(event.get(key), str) or not event[key].strip():
            raise ValueError(f"invalid initial_identity {key}")
    if not rows or any(row.get("initial_id") != event["initial_id"] for row in rows):
        raise ValueError("initial_identity must match initial_id on every update")
    scope = event.get("scope", "unknown")
    if scope not in ("unknown", "sampled", "partial", "full_declared"):
        raise ValueError("invalid initial_identity scope")
    for key, minimum in (("observed_numel", 0), ("total_numel", 1)):
        if key in event and (type(event[key]) is not int or event[key] < minimum):
            raise ValueError(f"invalid initial_identity {key}")
    seen, total = event.get("observed_numel"), event.get("total_numel")
    if seen is not None and total is not None and seen > total:
        raise ValueError("initial_identity observed_numel exceeds total_numel")
    if seen == 0 or (seen is not None and total is not None and seen < total):
        if scope == "full_declared":
            raise ValueError("initial_identity counts contradict full_declared")
        if scope == "unknown":
            scope = "partial"
    return {k: event[k] for k in fields if k in event} | {"scope": scope}


def join(rows, events, devices, seq_length=None, *, loss_tokens=None, timing_window=None):
    """Use one global update record per iteration, and one peak per device per source."""
    if seq_length is not None and (type(seq_length) is not int or seq_length <= 0):
        raise ValueError("expected a positive sequence length")
    updates, peaks, versions = {}, {}, {}
    spans, losses = {}, {}
    initial = None
    for event in events:
        kind = event["kind"]
        if kind == "peak":
            device, size, source = event["device"], event["bytes"], event["source"]
            group = peaks.setdefault(source, {})
            if (
                not source
                or not isinstance(device, str)
                or not device
                or (devices and device not in devices)
                or device in group
                or type(size) is not int
                or size < 0
            ):
                raise ValueError("invalid or duplicate device peak")
            group[device] = size
        elif kind == "initial_identity":
            if initial is not None:
                raise ValueError("duplicate initial_identity")
            initial = event
        elif kind == "update":
            reject_inline_observations(event)
            if "update_loss" in event:
                raise ValueError("use a separate update_loss marker with explicit reduction scope")
            i = event["iteration"]
            if type(i) is not int or i in updates or not 1 <= i <= len(rows):
                raise ValueError("invalid or duplicate global update evidence")
            updates[i] = event
        elif kind == "update_loss":
            i, value = event.get("iteration"), event.get("value")
            if (
                event.keys() - LOSS_FIELDS
                or type(i) is not int
                or i in losses
                or not 1 <= i <= len(rows)
                or event.get("reduction") != "global"
                or type(event.get("loss_steps")) is not int
                or event["loss_steps"] != 1
                or type(event.get("reported_tokens")) is not int
                or event["reported_tokens"] <= 0
                or type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                raise ValueError("expected a single, finite, globally reduced update_loss per step")
            losses[i] = event
        elif kind == "log_span":
            i = event["iteration"]
            if type(i) is not int or i in spans or not 1 <= i <= len(rows):
                raise ValueError("invalid or duplicate log_span")
            spans[i] = {}
            for key in ("time_steps", "loss_steps"):
                n = event.get(key)
                if type(n) is not int or not 1 <= n <= i:
                    raise ValueError(
                        f"iteration {i}: log_span {key}={n!r}, expected a positive count within this run"
                    )
                spans[i][key] = n
        elif kind == "implementation":
            if event["endpoint"] in versions or not event.get("digest"):
                raise ValueError("missing or duplicate implementation evidence")
            versions[event["endpoint"]] = event["digest"]
        else:
            raise ValueError("unknown observation type")

    if spans and set(spans) != {r["iteration"] for r in rows}:
        raise ValueError("log_span must cover every reported iteration")
    if losses and set(losses) != {r["iteration"] for r in rows}:
        raise ValueError("update_loss must cover every reported iteration")
    if timing_window is None:
        timing_window = (1, len(rows))
    first, last = timing_window
    if spans and not (type(first) is type(last) is int and 1 <= first <= last <= len(rows)):
        raise ValueError("invalid timing window for log_span")
    aggregates = []
    for i, span in sorted(spans.items()):
        if span["time_steps"] > 1 and first <= i <= last:
            raise ValueError(f"iteration {i}: log_span time_steps must be 1 in the timing window")
        if span["loss_steps"] > 1 and not losses:
            raise ValueError(
                f"iteration {i}: aggregate log_span loss_steps requires independent update_loss for every step"
            )
        if span["time_steps"] > 1 or span["loss_steps"] > 1:
            aggregates.append(dict(iteration=i, **span))
    missing = set()
    for row in rows:
        reject_inline_observations(row)
        i = row["iteration"]
        observed = updates.get(i, {})
        for field in EQUAL:
            if field in observed:
                if field in row and row[field] != observed[field]:
                    raise ValueError(f"iteration {i}: conflicting {field}")
                row[field] = observed[field]
        if seq_length:
            expected = row["samples"] * seq_length
            if row.setdefault("positions", expected) != expected:
                raise ValueError("unexpected position count")
        if "updated" in row and row["updated"] is not True:
            raise ValueError(f"iteration {i}: optimizer update not successful")
        for field in IDENTITY:
            if field in row and (not isinstance(row[field], str) or not row[field].strip()):
                raise ValueError(f"invalid {field}")
        for field in ("tokens", "reported_tokens", "positions"):
            if field in row and (type(row[field]) is not int or row[field] <= 0):
                raise ValueError(f"invalid {field}")
        if "tokens" in row and "positions" in row and row["tokens"] > row["positions"]:
            raise ValueError("tokens exceed positions")
        if "tokens" in row and row.get("reported_tokens", row["tokens"]) != row["tokens"]:
            raise ValueError(f"iteration {i}: loss token count differs from reported_tokens")
        if "update_loss" in row:
            raise ValueError("use a separate update_loss marker with explicit reduction scope")
        if losses:
            if (
                row.get("updated") is not True
                or row.get("reported_tokens") != losses[i]["reported_tokens"]
            ):
                raise ValueError(
                    f"iteration {i}: update_loss requires confirmed update and matching denominator"
                )
            value = losses[i]["value"]
            if (
                spans
                and spans[i]["loss_steps"] == 1
                and not agrees_with_print(row, value, loss_tokens)
            ):
                raise ValueError(f"iteration {i}: conflicting single-step log and update_loss")
            row["update_loss"] = value
        missing.update(set(EQUAL) - row.keys())
    result = dict(
        log_span="single_step" if spans else "unobserved",
        missing=sorted(missing),
        peak_bytes=peaks,
        implementations=versions,
        unobserved_devices={k: sorted(set(devices) - v.keys()) for k, v in peaks.items()},
    )
    if initial is not None:
        result["initial_identity"] = _initial_identity(initial, rows)
    if aggregates:
        result.update(log_span="mixed", aggregate_spans=aggregates)
    if losses:
        result["loss_source"] = "update_loss"
        result["loss_observations"] = [
            dict(iteration=r["iteration"], logged=r["loss"], update_loss=r["update_loss"])
            for r in rows
        ]
    return result


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(dict(observations=join(**request), rows=request["rows"]), allow_nan=False))
