"""End-to-end CPU fixtures for trace publication, attribution and model arithmetic."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


def write(path, value):
    path.write_text(json.dumps(value))
    return path


def test_capture_and_chrome_to_counterfactual(tool, module, tmp_path):
    trace = tmp_path / "capture.json"

    def event(name, stream, ts, dur):
        return dict(
            ph="X",
            name=name,
            cat="kernel",
            ts=ts,
            dur=dur,
            pid=7,
            args={"stream": stream, "device": 0, "correlation": 42},
        )

    raw = {
        "traceEvents": [
            {"ph": "X", "name": "launch", "cat": "cpu_op", "ts": 1, "dur": 2},
            event("end", 1, 10000, 1000),
            event("compute", 1, 1000, 8000),
            event("comm", 2, 1000, 6000),
            event("compute", 1, 9000, 1000),
        ]
    }
    exported = SimpleNamespace(export_chrome_trace=lambda path: write(Path(path), raw))
    profiler = SimpleNamespace(
        ProfilerActivity=SimpleNamespace(CPU=0, CUDA=1),
        profile=lambda activities: nullcontext(exported),
    )
    observer = module("cuda_observe").DeviceObserver(
        SimpleNamespace(profiler=profiler, cuda=SimpleNamespace(synchronize=lambda: None))
    )
    assert observer.capture_step(trace, lambda n: n + 1, 5) == 6
    with pytest.raises(ValueError):
        observer.capture_step(trace, lambda: pytest.fail("unexpected second call"))
    text = tool(
        "trace_events",
        trace,
        "--format",
        "chrome",
        "--category",
        "kernel",
        "--rank",
        0,
        "--step",
        7,
        "--scope",
        "a",
        "--serial-streams",
    )
    events = json.loads(text)
    by_name = {e["id"]: e for e in events}
    assert len(events) == 4
    assert by_name["a:1"]["after"] == ["a:4"]
    assert by_name["a:4"]["after"] == ["a:2"]
    assert by_name["a:3"]["after"] == []
    [summary] = json.loads(tool("trace_summary", stdin=text))
    assert summary["sum_ms"] == 16 and summary["busy_union_ms"] == 10
    assert summary["step"] == "7" and summary["hotspots"][0]["calls"] == 2
    # Explicit synchronization is supplied by the caller. Stream order alone misses it.
    graph = dict(events=events, edges=[["a:3", "a:1"]])
    projected = json.loads(
        tool("critical_path", "--zero", "a:2", "--measured-ms", 11, stdin=json.dumps(graph))
    )
    assert projected["parent_ms"] == 10
    assert projected["path"] == ["a:3", "a:1"]
    assert projected["duration_ms"] == 7 and projected["savings_ms"] == 3
    assert projected["replay_error_ms"] == 1
    by_name["a:2"]["ms"] = 3
    events.append(dict(id="extra", ms=5, after=["a:1"]))
    candidate = write(tmp_path / "variant.json", graph)
    observed = json.loads(tool("critical_path", "--candidate", candidate, stdin=text))
    assert observed["savings_ms"] == -2 and observed["duration_ms"] == 12


def test_ascend_csv_precise_spans_no_cross_device_or_unknown_step_merge(tmp_path, tool):
    src = tmp_path / "kernel_details.csv"
    src.write_text(
        "Rank ID,Step ID,Device Id,Stream Id,Name,Start Time(us),Duration(us)\n"
        "2,6,0,1,send,1700000000000000.001,0.003\n"
        "2,6,0,2,copy,1700000000000000.002,0.012\n"
        "2,6,0,1,send,1700000000000000.021,0.010\n"
        "2,6,1,1,other,1700000000000000.002,0.019\n"
        "2,,0,1,tail,1700000000000000.042,0.010\n",
        encoding="utf-8-sig",
    )
    args = (src, "--format", "kernel-csv", "--scope", "csv", "--serial-streams", "--rank")
    text = tool("trace_events", *args, 2)
    assert json.loads(text)[0]["start_ns"] == 1700000000000000001
    summary = json.loads(tool("trace_summary", stdin=text))
    assert len(summary) == 3
    first = summary[0]
    assert (first["sum_ms"], first["busy_union_ms"], first["gap_ms"]) == (25e-6, 23e-6, 7e-6)
    assert summary[-1]["step"] == "unassigned"
    tool("trace_events", *args, 1, code=2)
    tool("trace_events", *args, 2, "--step", 4, code=2)


def test_explicit_stream_assumptions_only(tool, tmp_path):
    src = tmp_path / "trace.csv"
    src.write_text("Start Time(us),Duration(us),Device ID,Stream ID\n0,2,0,1\n1,2,0,1\n")
    args = (src, "--format", "kernel-csv", "--scope", "r", "--rank", 0)
    assert all(e["after"] == [] for e in json.loads(tool("trace_events", *args)))
    tool("trace_events", *args, "--serial-streams", code=2)
    src.write_text("Start Time(us),Duration(us)\n0,2\n1,2\n")
    assert all(
        e["after"] == [] for e in json.loads(tool("trace_events", *args, "--serial-streams"))
    )


def test_per_rank_peak_shift_and_residuals(tool, tmp_path):
    def row(name, start, end, n, rank=0):
        return dict(storage_id=name, start=start, end=end, bytes=n, rank=rank)

    original = [row("a", 0, 2, 30), row("b", 1, 2, 20), row("c", 2, 3, 45), row("z", 2, 4, 30, 1)]
    changed = [original[0], *original[2:], row("d", 2, 3, 10)]
    variant = write(tmp_path / "variant.json", changed)
    capacity = write(tmp_path / "capacity.json", {"0": 52, "1": 40})
    result = json.loads(
        tool(
            "live_memory",
            "--candidate",
            variant,
            "--capacity",
            capacity,
            stdin=json.dumps(original),
        )
    )
    assert result["delta_bytes"] == {"0": 5, "1": 0}
    assert result["headroom_bytes"] == {"0": -3, "1": 10}
    predicted = write(tmp_path / "predicted", dict(step_ms=8, peak_bytes=result["peak_bytes"]))
    measured = write(tmp_path / "measured", dict(step_ms=7, peak_bytes={"0": 50}, local_ms=2))
    feedback = json.loads(tool("residuals", predicted, measured))
    assert {tuple(item["path"]): item["residual"] for item in feedback["differences"]} == {
        ("peak_bytes", "0"): -5,
        ("step_ms",): -1,
    }
    assert feedback["missing_measured"] == [["peak_bytes", "1"]]
    assert feedback["missing_predicted"] == [["local_ms"]]
    tool("live_memory", "--candidate", variant, stdin=json.dumps(original[:-1]), code=2)
    tool("residuals", predicted, write(measured, dict(step_ms=float("inf"))), code=2)
