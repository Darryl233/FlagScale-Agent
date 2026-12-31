"""Signed differences use explicit measurements, never a guessed latest value."""

import math
from decimal import Decimal


def incompatible_units(data):
    """Return only explicit conflicts. Never silently convert a forecast."""
    metric, unit = data.get("metric"), data.get("unit")
    if metric == "peak_bytes" and unit not in (None, "B", "bytes"):
        return {
            "peak_bytes": "peak_bytes is measured in bytes. A time unit belongs to step duration."
        }
    if metric in ("mean_step_ms", "step") and unit not in (None, "ms"):
        return {"mean_step_ms": "mean_step_ms needs milliseconds."}
    return {}


def _estimate(value):
    def finite(x):
        return type(x) is int or (type(x) is float and math.isfinite(x))

    return finite(value) or (
        isinstance(value, dict)
        and value.keys() == {"lower", "upper"}
        and all(finite(v) for v in value.values())
        and value["lower"] <= value["upper"]
    )


def peak_envelopes(metrics):
    """Summarize complete source maps without transferring device identities."""
    raw = metrics.get("peak_bytes") if isinstance(metrics, dict) else None
    if not isinstance(raw, dict):
        return {}
    result = {}
    for name, values in raw.items():
        if not isinstance(values, dict) or not values or _estimate(values):
            continue
        if not all(_estimate(value) for value in values.values()):
            continue
        result[name] = dict(
            devices=len(values),
            min_lower=min(v["lower"] if isinstance(v, dict) else v for v in values.values()),
            max_upper=max(v["upper"] if isinstance(v, dict) else v for v in values.values()),
        )
    return result


def forecast_brief(metrics):
    """Keep interval forecasts visible in the receiving investigator's first message."""
    fields = dict(
        predicted={k: v for k, v in metrics.items() if k != "peak_bytes" and _estimate(v)}
    )
    if "peak_bytes" in metrics:
        fields["peak_bytes_in_record"] = True
        if summary := peak_envelopes(metrics):
            fields["predicted_peak_envelope_bytes"] = summary
        elif _estimate(metrics["peak_bytes"]):
            fields["unmapped_peak_estimate"] = metrics["peak_bytes"]
    return fields


def forecast_check(data, devices=(), observed=None):
    """Check exact joins without guessing values, changing the forecast or selecting a trial."""
    excluded = incompatible_units(data)
    notes = list(excluded.values())
    window = data.get("window")
    valid_window = (
        isinstance(window, list)
        and len(window) == 2
        and all(type(x) is int for x in window)
        and 1 <= window[0] <= window[1]
    )
    if not valid_window:
        notes.append("Residuals need data.window=[first,last] in update steps.")
    elif observed is not None and window != observed["window"]:
        notes.append(f"window mismatch: prediction {window}, measurement {observed['window']}.")
        valid_window = False

    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    if not (metrics.keys() & {"mean_step_ms", "peak_bytes"}):
        notes.append(
            "For measure.residual use data.metrics.mean_step_ms "
            "or data.metrics.peak_bytes[source][device], as a number or numeric {lower,upper}. "
            "Text is not parsed."
        )
    if "mean_step_ms" in metrics and not _estimate(metrics["mean_step_ms"]):
        excluded["mean_step_ms"] = "mean_step_ms needs a number or numeric {lower,upper}."
    matched = 0
    if "peak_bytes" in metrics:
        peaks = metrics["peak_bytes"]
        if (
            not isinstance(peaks, dict)
            or not peaks
            or any(
                not isinstance(values, dict)
                or not values
                or _estimate(values)
                or not all(map(_estimate, values.values()))
                for values in peaks.values()
            )
        ):
            excluded.setdefault(
                "peak_bytes",
                "Use data.metrics.peak_bytes[source][device] in bytes with a number or numeric "
                "{lower,upper}. An aggregate range has no source or device mapping.",
            )
        else:
            for source, values in peaks.items():
                if devices and (unmatched := sorted(set(values).difference(devices))):
                    notes.append(f"peak_bytes.{source} keys outside the device set: {unmatched}.")
                if observed is not None:
                    actual = observed["evidence"]["peak_bytes"].get(source, {})
                    matched += len(values.keys() & actual.keys())
                    if absent := sorted(values.keys() - actual.keys()):
                        notes.append(f"No matching peak_bytes.{source} for {absent}.")
    notes.extend(reason for reason in excluded.values() if reason not in notes)
    available = (metrics.keys() & {"mean_step_ms", "peak_bytes"}) - excluded.keys()
    if observed is not None and not matched:
        available.discard("peak_bytes")
    return dict(
        window=window,
        window_matches=valid_window if observed is not None else None,
        matched_metrics=sorted(available) if valid_window else [],
        excluded_metrics=excluded,
        warnings=notes,
    )


def forecast_notes(data, devices=()):
    return forecast_check(data, devices)["warnings"]


def compare(store, observed, reference=None, forecast=None):
    actual = store.lookup(observed)
    left = actual["data"]
    result = {"observed": observed, "warnings": []}
    if not observed.startswith("measurement/"):
        raise ValueError("expected a measurement version")
    keys = ("metric", "unit", "window")
    if any(left.get(k) in (None, "", []) for k in keys):
        raise ValueError("measurement needs metric, unit, window")
    result.update({k: left[k] for k in keys})
    for name, ref, kind in [
        ("residual", forecast, "prediction"),
        ("delta", reference, "measurement"),
    ]:
        if not ref:
            continue
        other = store.lookup(ref)
        right = other["data"]
        if not ref.startswith(kind + "/") or any(left[k] != right.get(k) for k in keys):
            result["warnings"].append(f"{ref}: type, metric, unit or window mismatch")
            continue
        values = [left.get("value"), right.get("value")]
        if any(type(v) not in (int, float) or not Decimal(str(v)).is_finite() for v in values):
            result["warnings"].append(f"{ref}: invalid or missing number")
            continue
        a, b = map(lambda v: Decimal(str(v)), values)
        result[name] = {"lhs": observed, "rhs": ref, "values": values, "lhs_minus_rhs": str(a - b)}
        if name == "residual":
            result["prediction_order"] = "unknown"
            attempt = left.get("attempt")
            if attempt:
                start = store.lookup("attempt/" + attempt + "@1")
                ts, tf, te = start["at"], other["at"], actual["at"]
                if tf < ts < te and ref in start["links"].get("input", []):
                    result["prediction_order"] = "bound_before_intent"
                elif ts < tf < te:
                    result["prediction_order"] = "after_intent_before_measurement_record"
                elif tf > te:
                    result["prediction_order"] = "after_measurement_record"
                else:
                    result["warnings"].append("forecast binding or timestamp ordering unresolved")
        elif ref == observed or (left.get("attempt") and left["attempt"] == right.get("attempt")):
            result["warnings"].append("same observation or attempt; not an independent comparison")
    return result
