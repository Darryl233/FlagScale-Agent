"""A timer and a printed loss can reset independently of the print frequency."""

import pytest

from .test_measurement_streams import HEADER, OPTIONS, PREFIX, SPAN, UPDATE, event, logs
from flagscale_agent.react.training import measurements, reporting


def sample(
    tmp_path,
    *,
    counts=(2, 2),
    timing=(3, 4),
    losses=(12, 8, 6, 4),
    printed=(12, 10, 6, 4),
    control=None,
):
    train, peer = [], []
    for i, value in enumerate(printed, 1):
        header = (
            HEADER.replace("1/1", f"{i}/4")
            .replace("samples: 1", f"samples: {i}")
            .replace("loss: 2", f"loss: {value:.6e}")
            .replace("14 |", f"{100 if i < 3 else 7} |")
        )
        duration, denominator = counts if i == 2 else (1, 1)
        train.extend(
            [
                PREFIX + header,
                event(dict(UPDATE, iteration=i)),
                event(dict(SPAN, iteration=i, time_steps=duration, loss_steps=denominator)),
            ]
        )
    for i, value in enumerate(losses, 1):
        peer.append(
            event(
                dict(
                    kind="update_loss",
                    iteration=i,
                    value=value,
                    reduction="global",
                    loss_steps=1,
                    reported_tokens=4,
                )
            )
        )
    inputs = logs(tmp_path, train=train, peer=peer)
    return measurements.analyze(
        inputs, dict(OPTIONS, total=4, window=list(timing), atol=0.001, rtol=0.001), [], control
    )


def test_unscored_aggregate_is_retained_and_cannot_hide_a_failed_update(tmp_path):
    control = sample(tmp_path)
    result, rows = sample(
        tmp_path, losses=(12, 8.1, 6, 4), printed=(12, 10.05, 6, 4), control=control
    )
    assert result["value"] == 7
    assert result["failed_steps"] == [2]
    assert result["numerical"]["metric"] == "update_loss"
    assert rows[1]["loss"] == 10.05 and rows[1]["update_loss"] == 8.1
    scope = reporting.measurement_scope(result)
    assert scope["log_span"] == "mixed"
    assert (
        scope["aggregate_spans"]
        == scope["reference_aggregate_spans"]
        == [dict(iteration=2, time_steps=2, loss_steps=2)]
    )


def test_independent_loss_and_timer_spans(tmp_path):
    assert sample(tmp_path, counts=(1, 2), timing=(2, 3))[0]["value"] == 53.5
    assert sample(tmp_path, counts=(2, 1), losses=())[0]["value"] == 7


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"timing": (2, 3)}, "time_steps"),
        ({"losses": ()}, "loss_steps"),
        ({"losses": (12, 8, 6)}, "cover every"),
        ({"counts": (1, 1)}, "conflicting single-step"),
        ({"counts": (0, 1)}, "time_steps"),
        ({"counts": (3, 2)}, "time_steps"),
        ({"counts": (2, 3)}, "loss_steps"),
        ({"printed": (12, 10, 7, 4)}, "conflicting single-step"),
    ],
)
def test_unknown_or_conflicting_counts_are_not_promoted(tmp_path, changes, reason):
    with pytest.raises(ValueError, match=reason):
        sample(tmp_path, **changes)
