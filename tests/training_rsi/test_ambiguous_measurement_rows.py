"""Reject conflicting field and stream bindings without guessing logged spans."""

import json

import pytest

from .test_measurement_streams import HEADER, OPTIONS, PREFIX, SPAN, UPDATE, event, logs
from .test_native import CONTROL, LEASE, SETTINGS, call as call, launch, log, rt as rt
from .test_replica_updates import check, records
from flagscale_agent.react.training import measurements as m
from flagscale_agent.react.training.reporting import measurement_scope


def jsonl_rows(*, raw_loss=1, second_span=None, **fields):
    result = log(loss=raw_loss, ms=4).splitlines()
    result[-1] = json.dumps(dict(json.loads(result[-1]), **fields))
    for i in (1, 2):
        loss = dict(
            kind="update_loss",
            iteration=i,
            value=1,
            reduction="global",
            loss_steps=1,
            reported_tokens=4,
        )
        line = event(loss, "")
        if second_span is not None:
            span = dict(SPAN, iteration=i)
            if i == 2:
                span.update(second_span)
            line += event(span, "")  # Two explicitly marked objects on the same unprefixed line.
        result.append(line)
    return result


@pytest.mark.parametrize("fields", [dict(time_steps=2), dict(loss_steps=1), dict(log_span=SPAN)])
def test_inline_span_cannot_disappear_from_an_iteration_or_update(tmp_path, fields):
    paths = logs(tmp_path, a=jsonl_rows(raw_loss=99, **fields))
    with pytest.raises(ValueError, match="separate log_span"):
        m.analyze(paths, SETTINGS, ["d"])
    paths = logs(tmp_path, train=[PREFIX + HEADER, event(dict(UPDATE, **fields))])
    with pytest.raises(ValueError, match="separate log_span"):
        m.analyze(paths, OPTIONS, [])
    rows = records()
    rows[0].update(fields)
    with pytest.raises(ValueError, match="separate log_span"):
        check(tmp_path, rows)


def test_jsonl_aggregate_needs_independent_loss_and_single_step_time(tmp_path):
    def analyze(**span):
        rows = jsonl_rows(raw_loss=2, second_span=span)
        return m.analyze(logs(tmp_path, a=rows), SETTINGS, ["d"])

    with pytest.raises(ValueError, match="timing window"):
        analyze(time_steps=2, loss_steps=2)
    with pytest.raises(ValueError, match="conflicting single-step"):
        analyze(time_steps=1, loss_steps=1)
    result, rows = analyze(time_steps=1, loss_steps=2)
    assert rows[1]["loss"] == 2 and rows[1]["update_loss"] == 1
    assert measurement_scope(result)["aggregate_spans"] == [
        dict(iteration=2, time_steps=1, loss_steps=2)
    ]


def test_unobserved_jsonl_span_preserves_both_sources_and_warning(tmp_path):
    for raw in (1, 99):
        paths = logs(tmp_path, a=jsonl_rows(raw_loss=raw))
        result, rows = m.analyze(paths, SETTINGS, ["d"])
        scope = measurement_scope(result)
        assert scope["log_span"] == "unobserved" and scope["printed_only"]
        assert scope["loss_source"] == "update_loss"
        assert rows[1]["loss"] == raw and rows[1]["update_loss"] == 1
        assert "adjacent_headers" not in result["evidence"]


@pytest.mark.parametrize("other", ["14", "4", ""])
def test_duplicate_time_field_cannot_choose_first_value(tmp_path, other):
    header = HEADER + f" elapsed time per iteration (ms): {other} |"
    paths = logs(tmp_path, train=[PREFIX + header, event(SPAN), event(UPDATE)])
    with pytest.raises(ValueError, match="duplicate elapsed time"):
        m.analyze(paths, OPTIONS, [])


@pytest.mark.parametrize(
    "lines",
    [
        [PREFIX + " [default4]:" + HEADER, event(SPAN)],
        [PREFIX + HEADER, PREFIX + event(SPAN, "[default4]:")],
        [PREFIX + HEADER, event(SPAN), PREFIX + event(UPDATE)],
    ],
)
def test_nested_print_labels_never_certify_a_header_or_marker(tmp_path, lines):
    with pytest.raises(ValueError, match="ambiguous nested"):
        m.analyze(logs(tmp_path, train=lines), OPTIONS, [])


def test_nested_labels_outside_training_rows_are_out_of_scope(tmp_path):
    messages = [
        PREFIX + "[default4]: iteration scheduler notice",
        PREFIX + "[default4]: TRAINING_RSI_LOCAL",
        PREFIX + HEADER,
        event(SPAN),
        event(UPDATE),
    ]
    inputs = logs(tmp_path, train=messages, peer=[PREFIX + "[default1]:" + HEADER])
    result, rows = m.analyze(inputs, OPTIONS, [])
    assert rows[0]["line"] == 3 and result["workload_complete"]


def test_multiple_iteration_headers_on_one_line_cannot_share_fields(tmp_path):
    lines = [PREFIX + "iteration 1/1 | " + HEADER, event(SPAN)]
    with pytest.raises(ValueError, match="duplicate iteration"):
        m.analyze(logs(tmp_path, train=lines), OPTIONS, [])


def test_native_measurement_rejects_inline_span_before_recording_and_keeps_unknown_visible(
    call, rt
):
    launch(call, "base", "\n".join(jsonl_rows(second_span={})))
    base = call("measure", "training", experiment="base", **SETTINGS)
    assert not base["scope"]["printed_only"]
    launch(call, "bad", "\n".join(jsonl_rows(raw_loss=99, time_steps=2, loss_steps=1)))
    call("measure", "training", experiment="bad", error="separate log_span", **SETTINGS, **CONTROL)
    assert not rt.store.history("measurement/bad")
    launch(call, "trial", "\n".join(jsonl_rows(raw_loss=99)))
    trial = call("measure", "training", experiment="trial", **SETTINGS, **CONTROL)
    assert call("measure", "verify", observed=trial["ref"])["scope"]["printed_only"]
    pair = call("measure", "pairs", id="ab", groups=[[[base["ref"], "A"], [trial["ref"], "B"]]])
    assert pair["printed_only"] == [trial["ref"]]
    assert "按打印值折算" in call("report", "generate")["markdown"]
    call("experiment", "release", **LEASE)
