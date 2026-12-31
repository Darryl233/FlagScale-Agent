"""A global update loss must have one explicit source, with no ambiguous print fallback."""

import pytest

from .test_measurement_streams import HEADER, OPTIONS, PREFIX, SPAN, UPDATE, event, logs
from .test_replica_updates import check, records
from flagscale_agent.react.training import measurements as m


def test_update_cannot_silently_hide_an_embedded_loss(tmp_path):
    train = [PREFIX + HEADER, event(SPAN), event(dict(UPDATE, update_loss=5))]
    with pytest.raises(ValueError, match="separate update_loss"):
        m.extract(logs(tmp_path, train=train), OPTIONS, [])


@pytest.mark.parametrize("nested", [False, True])
def test_replica_cannot_report_a_global_update_loss_inside_a_fragment(tmp_path, nested):
    data = records()
    target = data[0]["loss"] if nested else data[0]
    target["update_loss"] = 5
    with pytest.raises(ValueError, match="separate update_loss"):
        check(tmp_path, data)


@pytest.mark.parametrize("second", ["5", "2", "2.0000"])
def test_two_lm_loss_fields_cannot_choose_a_value_or_precision(second):
    with pytest.raises(ValueError, match="duplicate lm loss"):
        list(m.steps.extract([HEADER + f" lm loss: {second} |"]))


def test_qualified_metrics_and_unseparated_headers_preserve_primary_loss():
    tokens = {}
    row = HEADER.replace("lm loss: 2", "aux lm loss: 9 | lm loss: 2.00 | loss scale: 10")
    rows = list(m.steps.extract([row, "iteration 1/1 lm loss: 3.0"], loss_tokens=tokens))
    assert [r["loss"] for r in rows] == [2, 3]
    assert tokens == {1: "2.00", 2: "3.0"}
