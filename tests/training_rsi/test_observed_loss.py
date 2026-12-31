"""Compare actual per-update observations without recovering them from a rolling mean."""

import pytest

from .test_measurement_streams import HEADER, PREFIX, SPAN, UPDATE, event, logs
from flagscale_agent.react.training import measurements as m, reporting

SETTINGS = dict(
    adapter="megatron", endpoint="train", total=2, window=[2, 2], atol=0.001, rtol=0.001
)
REFERENCE = ([12.45001, 12.27125], [12.450008392333984, 12.09249210357666])
TRIAL = ([12.45798, 12.26863], [12.457975387573242, 12.079290390014648])


def run(path, data, control=None, *, raw=True, change=None, single=False):
    printed, observed = data
    train, peer = [], []
    for i, (value, loss) in enumerate(zip(printed, observed), 1):
        header = (
            HEADER.replace("1/1", f"{i}/2")
            .replace("loss: 2", f"loss: {value}")
            .replace("samples: 1", f"samples: {i}")
        )
        train.extend([PREFIX + header, event(dict(UPDATE, iteration=i))])
        if single:
            train.append(event(dict(SPAN, iteration=i)))
        if raw:
            peer.append(
                dict(
                    kind="update_loss",
                    iteration=i,
                    value=loss,
                    loss_steps=1,
                    reduction="global",
                    reported_tokens=4,
                )
            )
    if change is not None:
        change(peer)
    traces = logs(path, train=train, peer=[event(x) for x in peer])
    return m.analyze(traces, SETTINGS, [], control)


def test_real_second_update_exposes_a_discrepancy_hidden_by_logged_average(tmp_path):
    logged = run(tmp_path, REFERENCE, raw=False)
    diagnostic, _ = run(tmp_path, TRIAL, logged, raw=False)
    assert diagnostic["failed_steps"] == [] and diagnostic["evidence"]["log_span_warning"]
    control = run(tmp_path, REFERENCE)
    result, rows = run(tmp_path, TRIAL, control)
    assert result["failed_steps"] == [2] and result["status"] == "failed"
    assert result["numerical"]["metric"] == "update_loss"
    assert result["numerical"]["max_error"] == pytest.approx(REFERENCE[1][1] - TRIAL[1][1])
    assert rows[1]["loss"] == 12.26863 and rows[1]["update_loss"] == TRIAL[1][1]
    info = result["evidence"]
    assert info["log_span"] == "unobserved"
    assert info["update_loss_sources"][1] == dict(
        endpoint="peer", stream="default7", line=2, iteration=2
    )
    assert info["loss_observations"][1]["logged"] == 12.26863
    assert reporting.measurement_scope(result)["loss_source"] == "update_loss"


@pytest.mark.parametrize("which", [True, False])
def test_mixed_loss_basis_cannot_be_compared(tmp_path, which):
    control = run(tmp_path, REFERENCE, raw=which)
    with pytest.raises(ValueError, match="mismatched loss sources"):
        run(tmp_path, TRIAL, control, raw=not which)


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows.pop(),
        lambda rows: rows.append(rows[0]),
        lambda rows: rows[0].update(reduction="local"),
        lambda rows: rows[0].pop("reduction"),
        lambda rows: rows[0].update(reported_tokens=5),
        lambda rows: rows[0].update(loss_steps=2),
        lambda rows: rows[0].update(value=True),
        lambda rows: rows[0].update(source="rolling_mean"),
        lambda rows: rows[0].update(metric="kl"),
        lambda rows: rows[0].update(updated=False),
    ],
)
def test_incomplete_local_or_ambiguous_loss_is_not_a_global_step(tmp_path, change):
    with pytest.raises(ValueError, match="update_loss"):
        run(tmp_path, TRIAL, change=change)


def test_independent_marker_does_not_override_conflicting_single_step_loss(tmp_path):
    control = run(tmp_path, ([2, 2], [2, 2]), single=True)
    with pytest.raises(ValueError, match="iteration 1:.*conflict.*update_loss"):
        run(tmp_path, ([18, 2], [2, 2]), control, single=True)


def test_single_step_check_uses_printed_precision_not_comparison_tolerance(tmp_path):
    data = (["1.245001E+01", "12.09249"], REFERENCE[1])
    result, rows = run(tmp_path, data, single=True)
    assert result["evidence"]["log_span"] == "single_step"
    assert rows[0]["update_loss"] == REFERENCE[1][0]
    for token in ("1.2450010E+01", "12.450010", "12.45002"):
        with pytest.raises(ValueError, match="iteration 1:.*conflict.*update_loss"):
            run(tmp_path, ([token, "12.09249"], REFERENCE[1]), single=True)


def test_deferred_global_sum_uses_observed_denominator_and_immutable_snapshot(module, monkeypatch):
    torch = pytest.importorskip("torch")
    collector = module("observations").UpdateLossCapture()
    pair = torch.tensor([36.0, 8.0])
    with monkeypatch.context() as mpatch:
        mpatch.setattr(torch.Tensor, "item", lambda *_: pytest.fail("host read inside capture"))
        collector.add(2, pair[0], pair[1])
        pair.mul_(0)
        collector.add(1, 8, 2)
    assert collector.events() == [
        dict(
            kind="update_loss",
            iteration=i,
            reduction="global",
            loss_steps=1,
            reported_tokens=n,
            value=x,
        )
        for i, n, x in [(1, 2, 4.0), (2, 8, 4.5)]
    ]
    with pytest.raises(ValueError, match="duplicate"):
        collector.add(2, 8, 2)


@pytest.mark.parametrize(
    "total,count", [(10, 1.1), (10, 0), (float("nan"), 8), (1, True), (float("inf"), 32)]
)
def test_deferred_loss_never_rounds_or_fills_invalid_evidence(module, total, count):
    collector = module("observations").UpdateLossCapture()
    collector.add(1, 8, 2)
    with pytest.raises(ValueError):
        collector.add(2, total, count)
        collector.events()
