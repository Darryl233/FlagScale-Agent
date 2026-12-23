"""Portable profile tools, with replay checked against the original DAG implementation."""

import json
import shutil
import subprocess

import pytest

from .conftest import SCRIPTS


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("compact replay requires a C++17 compiler")
    binary = tmp_path_factory.mktemp("cpp") / "replay"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-O2",
            SCRIPTS / "prediction/parallel_replay.cpp",
            "-o",
            binary,
        ],
        check=True,
    )

    def run(graph, out, *flags, code=0):
        r = subprocess.run(
            [str(binary), graph, out, *map(str, flags)], text=True, capture_output=True
        )
        assert r.returncode == code, r
        if code:
            assert not (out / "result.json").exists()
            return r.stderr
        result = json.loads(r.stdout)
        assert result == json.loads((out / "result.json").read_bytes())
        return result

    return run


def save(path, data):
    path.write_text(json.dumps(data))
    return path


def example(tool, tmp_path):
    def event(rank, n, name, start, duration, **data):
        return dict(
            id=f"p{rank}:{n}",
            run="one",
            step="17",
            rank=rank,
            scope=f"p{rank}",
            name=name,
            category="kernel",
            start_ns=start * 10**6,
            duration_ns=duration * 10**6,
            ms=duration,
            device="0",
            stream="3",
            **data,
        )

    collective = {"group": "g", "op": "all_reduce", "members": [2, 7], "seq": "44"}
    x = [
        event(2, 0, "producer", 1, 8, layer="block.3"),
        event(2, 1, "collect", 9, 2, after=["p2:0"], evidence={"collective": collective}),
        event(2, 2, "unused", 2, 5, gap="missing_source"),
    ]
    y = [
        event(7, 0, "collect", 1, 4, evidence={"collective": collective}),
        event(7, 1, "update", 10, 3, after=["p7:0"], evidence={"layer": "block.3"}),
    ]
    files = [save(tmp_path / name, data) for name, data in zip(("a", "b"), (x, y))]
    report = json.loads(tool("collective_dependencies", "--workers", 2, *files))
    assert report == json.loads(tool("collective_dependencies", *files))
    assert json.loads(tool("pipeline_dependencies", "--workers", 2, *files))["links"] == []
    path = save(tmp_path / "comm", report)
    args = ["--shard", files[0], "--shard", files[1], "--report", path, "--workers", 2]
    return files, path, args


def test_parallel_path_queries_and_counterfactuals(tool, replay, tmp_path):
    files, path, args = example(tool, tmp_path)
    graph = tmp_path / "graph"
    out = tmp_path / "replay"
    meta = json.loads(tool("parallel_graph", *args, "--output", graph, "--ranks", 7, 2))
    assert meta["ranks"] == [2, 7] and meta["links"] == {"after": 2, "collective": 2}
    original = tool("dependency_graph", *files, "--report", path)
    expected = json.loads(tool("critical_path", stdin=original))
    result = replay(graph, out, "--workers", 2, "--measured-ms", 12)
    assert result["duration_ms"] == expected["duration_ms"] == 11
    assert result["delta_ms"] == -1

    def query(*args):
        return json.loads(tool("profile_query", graph, *args))

    overview = query("overview", "--replay", out)
    assert overview["labeled_layers"] == 2 and overview["reports_without_digest"] == 0
    assert overview["replay"] == result
    p = ["--replay", out, "--path"]
    chain = query("events", *p, "--sort", "position", "--workers", 2, "--all")["rows"]
    assert [r["id"] for r in chain] == ["p2:0", "p7:1"]
    assert all(row["slack_ns"] == 0 for row in chain)
    assert (
        query("events", *p, "--sort", "position", "--offset", 1, "--limit", 1)["rows"] == chain[1:]
    )
    assert (
        query("events", *p, "--replay-start-ns", 8000000, "--replay-end-ns", 9000000, "--all")[
            "rows"
        ]
        == chain[1:]
    )
    summary = query("group", *p, "--by", "layer", "--all")["rows"]
    assert summary == [
        dict(layer="block.3", count=2, sum_ns=11000000, min_ns=3000000, max_ns=8000000)
    ]
    assert (
        query("group", "--by", "name", "--sort", "count", "--desc", "--limit", 1)["rows"][0]["name"]
        == "collect"
    )
    assert (
        query(
            "events",
            "--scope",
            "p7",
            "--layer",
            "block.3",
            "--name",
            "dat",
            "--category",
            "kernel",
            "--device",
            "0",
            "--stream",
            "3",
            "--all",
        )["returned"]
        == 1
    )
    assert query("events", "--start-ns", 9000000, "--end-ns", 10000000, "--all")["returned"] == 1
    assert (
        query("events", "--comm-group", "g", "--op", "all_reduce", "--seq", "44", "--limit", 2)[
            "returned"
        ]
        == 2
    )
    assert query("events", "--rank", 2, "--name", "%", "--all")["rows"] == []
    assert query("events", "--name", "' OR 1=1", "--all")["rows"] == []
    assert (
        query("events", "--event", "p7:0", "--replay", out, "--limit", 1)["rows"][0]["slack_ns"]
        == 4000000
    )
    assert (
        query("links", "--event", "p2:1", "--direction", "down", "--kind", "collective", "--all")[
            "rows"
        ][0]["dst"]
        == "p7:0"
    )
    upstream = query("links", "--event", "p7:1", "--direction", "up", "--depth", 2, "--all")["rows"]
    assert [(r["src"], r["depth"]) for r in upstream] == [("p7:0", 1), ("p2:1", 2)]
    assert query("gaps", "--event", "p2:2", "--reason", "missing_source", "--all")["returned"] == 1
    altered = tmp_path / "changed"
    idx = chain[0]["idx"]
    effect = replay(graph, altered, "--zero", idx)
    assert effect["savings_ms"] == 4 and effect["parent_ms"] == 11
    assert query("events", "--replay", altered, "--idx", idx, "--all")["rows"][0]["cost_ns"] == 0
    assert (
        replay(graph, tmp_path / "sink", "--sink", 1, "--cost-ns", idx, 12000000)["duration_ms"]
        == 14
    )
    replay(graph, tmp_path / "bad", "--zero", 10, code=1)
    tool("profile_query", graph, "events", "--path", "--limit", 1, code=2)
    tool("profile_query", graph, "events", code=2)
    tool("profile_query", graph, "events", "--limit", 0, code=2)
    other = tmp_path / "other"
    tool("parallel_graph", *args, "--output", other)
    tool("profile_query", other, "overview", "--replay", out, code=2)


def test_graph_provenance_rejections(tool, tmp_path):
    files, report, args = example(tool, tmp_path)
    tool("parallel_graph", *args, "--output", tmp_path / "bad-rank", "--ranks", 2, code=2)
    files[1].write_text(files[1].read_text() + " ")
    tool("parallel_graph", *args, "--allow-unbound", "--output", tmp_path / "bad-hash", code=2)
    raw = json.loads(report.read_text())
    del raw["inputs"]
    save(report, raw)
    tool("parallel_graph", *args, "--output", tmp_path / "missing", code=2)
    raw = json.loads(files[1].read_text())
    for e in raw:
        e["step"] = "18"
    save(files[1], raw)
    tool("parallel_graph", *args, "--output", tmp_path / "mixed", "--allow-unbound", code=2)


def test_launch_and_stream_edges_cycle_and_truncation(tool, tmp_path, replay):
    rows = [
        dict(
            run="a",
            scope="p",
            rank=5,
            step="6",
            id=str(i),
            name=str(i),
            start_ns=i * 10,
            duration_ns=2,
            category="cuda_runtime" if i < 2 else "kernel",
            pid=2,
            tid=4,
            correlation=str(1 + i % 2),
        )
        for i in range(4)
    ]
    trace = save(tmp_path / "events", rows)
    launch = save(tmp_path / "launch", json.loads(tool("launch_dependencies", trace)))
    graph = tmp_path / "g"
    meta = json.loads(
        tool("parallel_graph", "--shard", trace, launch, "--serial-launches", "--output", graph)
    )
    assert meta["links"] == {"launch": 2, "launch_thread": 1}
    assert replay(graph, tmp_path / "ok")["duration_ns"] == 4
    (graph / "0.edges").write_bytes(b"")
    assert "size" in replay(graph, tmp_path / "bad", code=1)
    rows[2]["after"] = ["3"]
    rows[3]["after"] = ["2"]
    save(trace, rows)
    cyclic = tmp_path / "cyclic"
    tool("parallel_graph", "--shard", trace, "--output", cyclic)
    assert "cycle" in replay(cyclic, tmp_path / "blocked", code=1)


def test_window_and_explicit_overlap_audit(tool, tmp_path):
    def event(name, start, duration, category="kernel"):
        return dict(
            name=name,
            ts=start,
            dur=duration,
            ph="X",
            cat=category,
            args={"device": 0, "stream": 1, "layer_id": 3},
        )

    source = save(
        tmp_path / "source",
        {
            "traceEvents": [
                event("warmup", 0, 2),
                event("step", 2, 7, "user_annotation"),
                event("A", 2, 4),
                event("B", 5.999, 3),
                event("other", 9, 8),
            ]
        },
    )
    audit = tmp_path / "changes"
    args = [
        source,
        "--format",
        "chrome",
        "--scope",
        "shard",
        "--rank",
        0,
        "--window-label",
        "step",
        "--serial-streams",
        "--category",
        "kernel",
    ]
    tool("trace_events", *args, code=2)
    rows = json.loads(tool("trace_events", *args, "--clip-overlaps", audit))
    assert [r["name"] for r in rows] == ["A", "B"]
    assert rows[0]["duration_ns"] == 3999 and rows[0]["layer"] == "3"
    assert rows[1]["after"] == ["shard:2"]
    assert json.loads(audit.read_text())[0]["overlap_ns"] == 1
    tool("trace_events", *args, "--clip-overlaps", audit, code=2)
    tool("trace_events", *args, "--window-label", "unknown", code=2)
