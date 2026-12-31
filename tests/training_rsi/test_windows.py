"""Arithmetic and comparability are separate even for the same observations."""

import json
import math

import pytest


def lines(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


def test_attempt_times_keep_retries_and_missing_participants(tool):
    start = 1_798_000_000_000_000_000
    failed = dict(id="first", device_count=4, nodes={
        "a": dict(start_ns=start + 1, end_ns=start + 30, exit_code=1),
        "b": dict(start_ns=start + 20, end_ns=start + 44, exit_code=2),
    })
    retry = dict(id="retry", device_count=2, nodes={
        "c": dict(start_ns=start + 50, end_ns=start + 150, exit_code=0)
    })
    data = json.dumps([failed, retry])
    out = json.loads(tool("attempt_times", stdin=data))
    assert out["known_device_ns"] == 372
    assert out["total_device_hours"] == 372 / 3_600_000_000_000
    assert out["attempts"][0]["exit_codes"] == {"a": 1, "b": 2}
    retry["nodes"]["x"] = None
    retry["nodes"]["y"] = {"start_ns": start}
    partial = json.loads(tool("attempt_times", stdin=json.dumps([failed, retry])))
    assert partial["incomplete"] == ["retry"] and partial["total_device_hours"] is None
    assert partial["known_device_ns"] == 172
    assert partial["attempts"][1]["missing_times"] == ["x", "y"]
    tool("attempt_times", stdin=json.dumps([failed, failed]), code=2)
    tool("attempt_times", stdin=data.replace('"a":', '"b":'), code=2)
    failed["nodes"]["a"]["end_ns"] = start
    tool("attempt_times", stdin=json.dumps([failed]), code=2)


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
    assert result["mean_step_ms"] == 100
    assert result["mean_tflops_per_gpu"] == (90 * 25 + 110 * 35) / 200
    assert result["mfu_percent"] == pytest.approx(100 * 30.5 / 60)
    assert "tokens_s" not in result
    rows[1]["tokens"], rows[2]["tokens"] = 48, 52
    wall = json.loads(
        tool("performance", "--first", 2, "--last", 3, "--elapsed-ms", 250, stdin=lines(rows))
    )
    assert wall["tokens_s"] == 400 and wall["mean_step_ms"] == 125 and "mfu_percent" not in wall
    assert wall["mean_tflops_per_gpu"] == pytest.approx(6100 / 250)


def test_workload_positions_are_not_effective_tokens(tool):
    def measure(rows, code=0):
        return tool("performance", "--first", 1, "--last", 2, stdin=lines(rows), code=code)

    rows = [dict(iteration=i, step_ms=500, positions=16) for i in (1, 2)]
    raw = json.loads(measure(rows))
    assert raw["positions_s"] == 32 and "tokens_s" not in raw
    rows[0]["tokens"], rows[1]["tokens"] = 14, 16
    effective = json.loads(measure(rows))
    assert effective["positions_s"] == 32 and effective["tokens_s"] == 30
    rows[1]["tokens"] = 17  # Even if the total still fits, this step cannot.
    measure(rows, code=2)
    del rows[1]["tokens"]
    measure(rows, code=2)


def test_named_logs_keep_origin_and_repeated_observations(tool, tmp_path):
    first, last = tmp_path / "first.log", tmp_path / "last.log"
    first.write_text("initializing\n")
    last.write_text("ready\niteration 1/3 | consumed samples: 4 |\n")
    row = json.loads(tool("megatron_steps", first, last))
    assert row == {"source": str(last), "line": 2, "iteration": 1, "consumed": 4}
    first.write_text("iteration 1/3 | consumed samples: 4 |\n")
    items = [json.loads(line) for line in tool("megatron_steps", first, last).splitlines()]
    assert items == [dict(row, source=str(first), line=1), row]
    last.write_text("iteration 1/3 | lm loss: NaN |\n")
    assert not tool("megatron_steps", first, last, code=2)
    assert not tool("megatron_steps", first, tmp_path / "missing", code=2)


def test_iteration_total_is_checked_per_job_before_windowing(tool, tmp_path):
    # The standalone log excerpt can start mid-run and end before the total.
    raw = "iteration 2 / 3 | lm loss: 1.2 |\n"
    args = ("megatron_steps", "--expected-total", 3)
    row = json.loads(tool(*args, stdin=raw))
    assert row == {"iteration": 2, "total_iterations": 3, "loss": 1.2}
    first = tmp_path / "first.log"
    last = tmp_path / "last.log"
    first.write_text(raw)
    for header in ("3/4", "3/30", "3/", "3/3.5", "4/3"):
        last.write_text(f"iteration {header} | lm loss: 1.2 |\n")
        assert not tool(*args, first, last, code=2)
    assert not tool("megatron_steps", "--expected-total", 0, stdin=raw, code=2)


def test_sparse_logs_keep_missing_fields_unknown(tool):
    assert json.loads(tool("megatron_steps", stdin="iteration 7/10 | lm loss: 1.0 |")) == {
        "iteration": 7,
        "loss": 1.0,
    }
    tool("megatron_steps", stdin="iteration 3/5 | lm loss: NaN |", code=2)
    tool("megatron_steps", stdin="initializing\n", code=2)


def test_optimizer_observations_keep_zero_and_distinguish_missing(tool, tmp_path):
    raw = (
        "iteration 1/1 | decoupled learning rate: 4.0 | learning rate: 1e-5 | loss scale: 1.0 "
        "| grad norm: 0.0 | number of skipped iterations: 0 | number of nan iterations: 0 |\n"
    )
    args = ("megatron_steps", "--require", "skipped", "--require", "grad_norm")
    assert json.loads(tool(*args, stdin=raw)) == {
        "iteration": 1, "learning_rate": 1e-5, "grad_norm": 0, "loss_scale": 1,
        "skips": 0, "nan": 0, "skipped": False,
    }
    assert "learning_rate" not in json.loads(tool(*args, stdin=raw.replace("learning rate: 1e-5", "")))
    tool(*args, stdin=raw.replace("nan iterations: 0", "nan iterations: 0.5"), code=2)
    tool(*args, stdin=raw.replace("grad norm: 0.0", "grad norm: inf"), code=2)
    missing = tmp_path / "incomplete.log"
    missing.write_text(raw + "iteration 2/2 | grad norm: 1.0 |\n")
    assert not tool(*args, missing, code=2)
    skipped = json.loads(tool(*args, stdin=raw.replace("skipped iterations: 0", "skipped iterations: 1")))
    assert skipped["skipped"] is True and skipped["skips"] == 1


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


@pytest.mark.parametrize("longer", ["reference", "other"])
def test_compare_explicit_prefix_validates_both_full_traces(tool, traces, longer):
    a, b, rows = traces
    b.write_text(lines(rows[:2]))
    paths = (a, b) if longer == "reference" else (b, a)
    args = [
        *paths,
        "--first", 8, "--last", 9, "--metric", "objective",
        "--atol", 0, "--rtol", 0, "--equal", "sample_id", "tokens",
    ]
    # No implicit truncation, even if the requested comparison fits both files.
    tool("compare_updates", *args, code=2)
    end = f"--{longer}-last"
    tool("compare_updates", *args, end, 8, code=2)
    tool("compare_updates", *args, end, 11, code=2)
    report = json.loads(tool("compare_updates", *args, end, 10))
    assert report["comparison"] == {"first": 8, "last": 9}
    assert report["validated_last"][longer] == 10
    assert [r["iteration"] for r in report["updates"]] == [8, 9]
    rows[0]["sample_id"] = "changed"
    b.write_text(lines(rows[:2]))
    changed = json.loads(tool("compare_updates", *args, end, 10, code=1))
    assert changed["updates"][0]["mismatched"] == ["sample_id"]


@pytest.mark.parametrize("bad", [{"skipped": True}, {"iteration": 11}, {"objective": None}])
def test_prefix_never_hides_invalid_tail(module, traces, bad):
    a, b, rows = traces
    b.write_text(lines(rows[:2]))
    rows[-1].update(bad)
    a.write_text(lines(rows))
    with pytest.raises(ValueError):
        module("compare_updates").compare(
            a, b, 8, 9, ["sample_id"], "objective", 0, 0, reference_last=10
        )


def test_compare_updates_decimal_boundaries(tool, tmp_path):
    a, b = tmp_path / "ref", tmp_path / "other"
    args = [
        a, b, "--first", 1, "--last", 2, "--metric", "loss",
        "--atol", "1e-3", "--rtol", "0.001", "--equal", "tokens",
    ]

    def trace(lo, hi):
        return "".join(
            f'{{"iteration":{i},"skipped":false,"tokens":12,"loss":{x}}}\n'
            for i, x in enumerate([lo, hi], 1)
        )

    a.write_text(trace("1.0", "1"))
    b.write_text(trace("0.998", "1.002"))
    checked = json.loads(tool("compare_updates", *args))
    assert all(row["within_tolerance"] for row in checked["updates"])
    assert checked["max_error"] == 0.002
    # Both values round to the accepted boundary if parsed as binary floats.
    b.write_text(trace("0.99799999999999999", "1.00200000000000001"))
    checked = json.loads(tool("compare_updates", *args, code=1))
    assert not any(row["within_tolerance"] for row in checked["updates"])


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
