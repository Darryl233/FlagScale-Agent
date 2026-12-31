"""A timing hypothesis can be inspected, never used to replace log values."""

import hashlib
import json
from pathlib import Path

import pytest

from .test_native import call as call
from .test_runtime import rt as rt


def row(i, t, ms=2000.0, prefix="[default7]:", n=10):
    return (
        f"{prefix} [2026-12-26 {t}] iteration {i}/{n} | "
        f"elapsed time per iteration (ms): {ms} | lm loss: 1.125 |"
    )


def span(i, time_steps, loss_steps=1, prefix="[default7]:"):
    return (
        prefix
        + "TRAINING_RSI "
        + json.dumps(
            dict(kind="log_span", iteration=i, time_steps=time_steps, loss_steps=loss_steps)
        )
    )


def inspect(call, *lines):
    log = Path("sample.log")
    raw = ("\n".join(lines) + "\n").encode()
    log.write_bytes(raw)
    data = call("measure", "intervals", log=str(log))
    assert data["diagnostic_only"] and data["sha256"] == hashlib.sha256(raw).hexdigest()
    assert log.read_bytes() == raw
    return data


def test_signed_hypotheses_preserve_legacy_projection_and_raw_counts(call):
    data = inspect(
        call,
        row(1, "17:57:48.715354", 362792.7),
        span(1, 1),
        "other output",
        row(2, "17:58:47.320780", 210698.7),
        span(2, 2),
        row(3, "17:59:48.154719", 60833.3),
    )
    assert data["iteration_lines"] == 3
    assert data["adjacent_headers"] == [
        dict(
            first=1,
            last=2,
            previous_line=1,
            line=4,
            log_gap_ms=58605.426,
            reported_step_ms=210698.7,
        ),
        dict(
            first=2, last=3, previous_line=4, line=6, log_gap_ms=60833.939, reported_step_ms=60833.3
        ),
    ]
    a, b = data["hypotheses"]
    assert (a["single_step_residual_ms"], a["prefix_mean_residual_ms"]) == (152093.274, -0.726)
    assert (b["single_step_residual_ms"], b["prefix_mean_residual_ms"]) == (-0.639, -299731.439)
    assert a["prefix"] == "default7" and a["timestamp_digits"] == [6, 6]
    assert (a["previous_span_line"], a["span_line"], b["previous_span_line"]) == (2, 5, 5)
    assert data["explicit_spans"][1] == dict(
        line=5, prefix="default7", header_line=4, iteration=2, time_steps=2, loss_steps=1
    )
    assert "loss" not in json.dumps(data["hypotheses"])
    assert "status" not in data and "performance" not in data


@pytest.mark.parametrize(
    "second,reason",
    [
        (row(2, "00:00:01"), "non_increasing_timestamp"),
        (row(2, "00:00:00"), "non_increasing_timestamp"),
        (row(2, "00:00:03", prefix="[default3]:"), "different_print_stream"),
        (row(2, "00:00:03", prefix=""), "different_print_stream"),
        (row(2, "00:00:03", prefix="[arbitrary]:"), "ambiguous_header_or_unknown_prefix"),
        (row(2, "00:00:03", n=20), "different_iteration_total"),
        (row(2, "00:00:03.3333333"), "timestamp_would_be_truncated"),
        (row(2, "00:00:03."), "missing_or_truncated_timestamp"),
        (row(2, "00:60:03"), "invalid_timestamp"),
        (row(1, "00:00:03"), "nonconsecutive_iterations"),
        (row(3, "00:00:03"), "nonconsecutive_iterations"),
    ],
)
def test_ambiguous_headers_have_no_residuals(call, second, reason):
    a, b, c = inspect(call, row(1, "00:00:01"), second, row(4, "00:00:08"), row(5, "00:00:10"))[
        "hypotheses"
    ]
    assert a["unavailable"] == reason and not any("residual" in k for k in a)
    assert all("prefix_mean_residual_ms" not in v for v in (a, b, c))
    assert c["single_step_residual_ms"] == 0 and c["prefix_unavailable"]


def test_prefix_requires_first_printed_iteration_and_respects_precision(call):
    result = inspect(call, row(6, "00:00:01", prefix=""), row(7, "00:00:03.200", prefix=""))
    (only,) = result["hypotheses"]
    assert only["timestamp_digits"] == [0, 3]
    assert only["single_step_residual_ms"] == -200
    assert "prefix_mean_residual_ms" not in only


def test_foreign_duplicate_and_invalid_counters_never_bind_to_local_headers(call):
    data = inspect(
        call,
        row(1, "00:00:01"),
        span(1, 1, prefix="[default2]:"),
        span(1, True),
        row(2, "00:00:02"),
        span(2, 2),
        span(2, 1),
        span(2, 1, prefix=""),
        "[default7]:TRAINING_RSI {bad",
    )
    assert data["invalid_marker_lines"] == [8]
    assert len(data["explicit_spans"]) == 5
    assert all(s["unbound"] for s in data["explicit_spans"])
    (first,) = data["hypotheses"]
    assert "span_line" not in first and "previous_span_line" not in first


def test_pre_update_counter_sequence_stays_unmodified(call):
    data = inspect(
        call,
        span(1, 0, 0),
        row(1, "00:00:01"),
        span(2, 1, 1),
        row(2, "00:00:02"),
        span(3, 0, 0),
        row(3, "00:00:03"),
    )
    assert "本步计入后" in data["note"]
    assert [s["time_steps"] for s in data["explicit_spans"]] == [0, 1, 0]
    assert [s.get("unbound") for s in data["explicit_spans"]] == [
        "invalid_counts",
        None,
        "invalid_counts",
    ]
    valid = inspect(call, span(1, 1), row(1, "00:00:01"))
    assert "无效 log_span" not in valid["note"]


def test_marker_inventory_names_custom_diagnostics_without_importing_their_contents(call):
    other = 'TRAINING_RSI {"kind":"registered_coverage","matches":true}'
    data = inspect(call, other, other + other, 'TRAINING_RSI {"kind":[]}', span(1, 1))
    assert data["marker_counts"] == {
        "registered_coverage": {"first_line": 1, "count": 3},
        "log_span": {"first_line": 4, "count": 1},
    }
    assert data["invalid_marker_lines"] == [3]
    assert "matches" not in json.dumps(data)
