"""Arithmetic and comparability are separate even for the same observations."""

import json
import math

import pytest


def lines(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


def test_log_to_window(tool):
    raw = "setup\n" + "".join(
        f"  iteration  {i}/ 3 | consumed samples: {i * 2} | elapsed time per iteration (ms): {ms}"
        f" | throughput per GPU (TFLOP/s/GPU): {rate} | global batch size: 2 | lm loss: 7.41E-01"
        " | number of skipped iterations: 0 | number of nan iterations: 0 |\n"
        for i, ms, rate in [(1, 700, 1), (2, 90, 25), (3, 110, 35)]
    )
    log = tool("megatron_steps", stdin=raw)
    rows = [json.loads(line) for line in log.splitlines()]
    assert rows[0]["loss"] == pytest.approx(0.741)
    assert rows[-1]["consumed"] == 6 and rows[-1]["skipped"] is False
    result = json.loads(tool("performance", "--first", 2, "--last", 3, "--peak", 60, stdin=log))
    assert result["mean_step_ms"] == 100 and result["mfu_percent"] == 50
    assert "tokens_s" not in result
    rows[1]["tokens"], rows[2]["tokens"] = 48, 52
    wall = json.loads(
        tool("performance", "--first", 2, "--last", 3, "--elapsed-ms", 250, stdin=lines(rows))
    )
    assert wall["tokens_s"] == 400 and wall["mean_step_ms"] == 125 and "mfu_percent" not in wall


def test_sparse_logs_keep_missing_fields_unknown(tool):
    assert json.loads(tool("megatron_steps", stdin="iteration 7/10 | lm loss: 1.0 |")) == {
        "iteration": 7,
        "loss": 1.0,
    }
    tool("megatron_steps", stdin="iteration 3/5 | lm loss: NaN |", code=2)
    tool("megatron_steps", stdin="initializing\n", code=2)


def test_nonzero_skips_rejected_even_if_nan_count_is_missing(tool):
    log = tool(
        "megatron_steps",
        stdin="iteration 1/2 | elapsed time per iteration (ms): 25 | number of skipped iterations: 1 |",
    )
    assert json.loads(log)["skips"] == 1
    tool("performance", "--first", 1, "--last", 1, stdin=log, code=2)


@pytest.mark.parametrize("indices", [[1], [1, 3], [1, 2, 2, 3], [3, 2, 1], []])
def test_invalid_windows(module, indices):
    rows = [dict(iteration=i, step_ms=2) for i in indices]
    with pytest.raises(ValueError):
        module("performance").summarize(rows, 1, 3)


@pytest.mark.parametrize(
    "change",
    [
        {"step_ms": math.nan},
        {"step_ms": 0},
        {"step_ms": True},
        {"step_ms": -1},
        {"tokens": 1.5},
        {"tokens": 0},
        {"skipped": True},
        {"nan": 1},
        {"tflops_per_gpu": math.inf},
    ],
)
def test_bad_observation(module, change):
    row = {"iteration": 10, "step_ms": 3, **change}
    with pytest.raises(ValueError):
        module("performance").summarize([row], 10, 10)


def test_wall_time_alone_and_peak_requires_measured_rates(module):
    stats = module("performance")
    rows = [{"iteration": 0, "tokens": 100}]
    assert stats.summarize(rows, 0, 0, elapsed_ms=50)["tokens_s"] == 2000
    with pytest.raises(ValueError):
        stats.summarize(rows, 0, 0, elapsed_ms=50, peak=100)


@pytest.fixture
def traces(tmp_path):
    rows = [
        dict(
            iteration=i,
            samples=2,
            tokens=100,
            skipped=False,
            sample_id=f"a{i}",
            mask_id="m",
            custom_source=[9, 3],
            objective=2.0,
        )
        for i in [8, 9, 10]
    ]
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text(lines(rows))
    return a, b, rows


def test_arbitrary_fields_and_return_codes(traces, tool):
    a, b, rows = traces
    args = [
        a,
        b,
        "--first",
        8,
        "--last",
        10,
        "--metric",
        "objective",
        "--atol",
        0.001,
        "--rtol",
        0.001,
        "--equal",
        "samples",
        "tokens",
        "sample_id",
        "mask_id",
        "custom_source",
    ]
    rows[0]["objective"] = 2.002
    b.write_text(lines(rows))
    assert json.loads(tool("compare_updates", *args))["max_error"] == pytest.approx(0.002)
    rows[0].update(mask_id="m2", custom_source=[3, 9])
    rows[1]["objective"] = 2.01
    b.write_text(lines(rows))
    observed = json.loads(tool("compare_updates", *args, code=1))["updates"]
    assert observed[0]["mismatched"] == ["mask_id", "custom_source"]
    assert not observed[1]["within_tolerance"]
    b.write_text(lines(rows[:-1]))
    tool("compare_updates", *args, code=2)


@pytest.mark.parametrize(
    "bad",
    [
        {"skipped": True},
        {"skipped": 0},
        {"nan": 1},
        {"iteration": 10},
        {"objective": math.nan},
        {"objective": True},
        {"tokens": -3},
        {"samples": 1.5},
        {"mask_id": ""},
        {"sample_id": None},
    ],
)
def test_incomplete_or_bad_updates(module, traces, bad):
    a, b, rows = traces
    rows[0].update(bad)
    b.write_text(lines(rows))
    with pytest.raises(ValueError):
        module("compare_updates").compare(
            a, b, 8, 10, ["samples", "tokens", "sample_id", "mask_id"], "objective", 0, 0
        )


def test_paired_stats_preserve_order_and_negative_savings(tool):
    def entry(key, arm, ms):
        return dict(id=key, arm=arm, ms=ms)

    pairs = [
        [entry("r1", "A", 12), entry("r2", "B", 7)],
        [entry("r3", "B", 9), entry("r4", "A", 8)],
    ]
    result = json.loads(tool("paired_stats", stdin=json.dumps(pairs)))
    assert result["pairs"] == [
        dict(ids=["r1", "r2"], order="AB", savings_ms=5),
        dict(ids=["r3", "r4"], order="BA", savings_ms=-1),
    ]
    assert result["range_ms"] == {"A": 4, "B": 2}
    assert result["step_reduction_percent"] == pytest.approx(20)
    assert result["equal_work_throughput_gain_percent"] == pytest.approx(25)
    one = json.loads(tool("paired_stats", stdin=json.dumps(pairs[:1])))
    assert len(one["pairs"]) == 1 and "winner" not in one
    tool("paired_stats", stdin=json.dumps(pairs + pairs), code=2)
