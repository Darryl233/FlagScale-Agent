"""Research-visible analytical receipts. All data is synthetic and local."""

import json
from types import SimpleNamespace

import pytest

from .test_native import call as call
from .test_parallel_profile import example
from .test_profile_step import needs_cpp, sample as sample
from .test_runtime import rt as rt
from flagscale_agent.react.training.analysis_tools import Profile


def test_critical_path_receipt_idempotent_bounded_and_exact(call, rt, tmp_path):
    trace = tmp_path / "dag.json"
    graph = {
        "events": [dict(id=str(i), ms=1, resources=["stream"]) for i in range(500)],
        "analysis": {"ranks": [3], "run": "test", "step": "12"},
    }
    trace.write_text(json.dumps(graph))
    q = rt.store.record("main", "question", "path", {"commitment": "trace"})
    args = dict(input=trace.name, filters={"measured_ms": 501}, sources=[q])
    a = call("profile", "critical_path", **args)
    assert a["ref"].startswith("profile/") and a["ref"].endswith("@1")
    assert call("profile", "critical_path", **args) == a
    receipt = rt.store.lookup(a["ref"])
    assert receipt["links"] == {"input": [q]}
    data = receipt["data"]
    assert data["events"] == data["path_size"] == 500
    assert data["duration_ms"] == 500 and data["replay_error_ms"] == 1
    assert data["ranks"] == [3] and data["role"] == "main"
    assert not set(data) & {"finish_ms", "path", "path_events", "slack_ms"}
    assert call("research", "decisions")["decisions"][0]["evidence"] == [a["ref"]]
    assert len(call("research", "board")["profile"]) == 1

    # Same path and summary, different source bytes. Never overwrite the earlier analysis.
    graph["events"][0]["name"] = "a new capture"
    trace.write_text(json.dumps(graph))
    b = call("profile", "critical_path", **args)
    assert b["ref"] != a["ref"] and rt.store.lookup(a["ref"]) == receipt
    assert rt.store.lookup(b["ref"])["data"]["input_sha256"] != data["input_sha256"]
    call("research", "record", kind="profile", id="fake", data={}, error="reserved")


def test_profile_worker_scope_and_write_access_checked_before_execution(rt, tmp_path, monkeypatch):
    s = rt.store
    q = s.record("main", "question", "trace", {}, issue="trace")
    other = s.record("main", "question", "other", {}, issue="other")
    s.delegate("worker", dict(role="attribution", investigation="trace", sources=[q]), "check")
    rt.actor = "worker"
    rt.issue = "trace"
    grant = SimpleNamespace(
        contract=SimpleNamespace(constraints={"writable": [str(tmp_path / "own")]})
    )
    monkeypatch.setattr(rt.ledger, "get", lambda _: grant)
    profile = Profile(rt)
    for action in ("step", "build", "replay"):
        assert "writable contract" in profile.execute(action, output="foreign")
        assert "out-of-scope" in profile.execute(action, output="own/ok", sources=[other])
    assert not (tmp_path / "own").exists() and not (tmp_path / "foreign").exists()
    trace = tmp_path / "events.json"
    trace.write_text('[{"id":"a","ms":1}]')
    assert "out-of-scope" in profile.execute("critical_path", input=trace.name, sources=[other])
    assert "out-of-scope" in profile.execute(
        "critical_path", input=trace.name, sources=["question/trace@2"]
    )
    assert "versioned" in profile.execute("critical_path", input=trace.name, sources=[trace.name])
    raw = profile.execute("critical_path", input=trace.name, sources=[q])
    row = s.lookup(json.loads(raw)["ref"])
    assert row["data"]["role"] == "attribution"
    assert row["links"]["input"] == [q, "delegation/worker@1"]
    assert not any(r["ref"].startswith("profile/") for r in s.heads("other"))


@needs_cpp
def test_step_scope_and_replay_receipt_are_queried_without_new_writes(sample, call, rt):
    for rank in (2, 7):
        with sample(rank):
            pass
    result = call("profile", "step", input="batch", output="observed", ranks=[2, 7], measured_ms=12)
    assert "ref" not in result
    (record,) = call("research", "board")["profile"]
    row = rt.store.lookup(record["ref"])["data"]
    assert row["ranks"] == [2, 7] and row["duration_ms"] == 11
    assert row["included_ranks"] == [2, 7] and row["rank_inventory_supplied"]
    assert row["summary"]["cross_rank_links"] == 2 and row["delta_ms"] == -1
    assert row["output"] == "observed/summary.json" and row["replay_error_ms"] == 1
    call("profile", "query", graph=result["graph"], replay=result["replay_dir"])
    call("profile", "events", graph=result["graph"], filters={"limit": 1})
    assert call("research", "board")["profile"] == [record]


@needs_cpp
def test_build_replay_scope_links_and_registration_failure(call, tool, tmp_path, rt, monkeypatch):
    files, path, _ = example(tool, tmp_path)
    s = rt.store
    q = s.record("main", "question", "delay", {"commitment": "replay"})
    args = dict(shards=[[str(f)] for f in files], reports=[str(path)], output="graph", sources=[q])
    build = call("profile", "build", **args)
    data = s.lookup(build["ref"])["data"]
    assert data["output"] == "graph/manifest.json" and data["ranks"] == [2, 7]
    assert not data["rank_inventory_supplied"] and data["cross_rank_links"] == 2
    replay = call("profile", "replay", graph="graph", output="replay", sources=[build["ref"]])
    item = s.lookup(replay["ref"])
    assert item["links"]["input"] == [build["ref"]]
    assert item["data"]["graph_id"] == data["graph_id"] and item["data"]["ranks"] == [2, 7]
    assert item["data"]["output"] == "replay/result.json"
    assert s.decision_context("main")["decisions"][0]["evidence"] == [build["ref"], replay["ref"]]

    def fail_record(*args, **kw):
        raise OSError("read only ledger")

    monkeypatch.setattr(s, "record", fail_record)
    done = call("profile", "build", **dict(args, output="done"))
    assert done["graph_id"] and "Do not rerun" in done["receipt_warning"]
    assert (tmp_path / "done" / "manifest.json").exists()


def test_profile_build_honors_explicit_rank_inventory(call, tmp_path):
    shard = tmp_path / "rank0.json"
    shard.write_text(
        json.dumps(
            [
                dict(
                    id="r0:0",
                    run="pilot",
                    step="7",
                    rank=0,
                    scope="r0",
                    name="compute",
                    category="kernel",
                    start_ns=0,
                    duration_ns=20,
                )
            ]
        )
    )
    call(
        "profile",
        "build",
        shards=[[shard.name]],
        ranks=[0, 1],
        output="absent",
        error="rank inventory",
    )
    assert not call("research", "board")["profile"]


@needs_cpp
def test_single_rank_reports_missing_peers_and_measured_delta(call, tool, rt, tmp_path):
    files, _, _ = example(tool, tmp_path)
    single = files[0]
    local = tmp_path / "isolated.json"
    local.write_text(tool("collective_dependencies", single))
    b = call(
        "profile",
        "build",
        shards=[[str(single)]],
        reports=[str(local)],
        ranks=[2],
        output="single",
        sources=[],
    )
    assert b["gaps"]["incomplete_or_duplicate_participants"] == 1
    r = call(
        "profile", "replay", graph="single", output="model", measured_ms=12, sources=[b["ref"]]
    )
    assert r["duration_ms"] == 10 and r["delta_ms"] == -2
    for ref in [b["ref"], r["ref"]]:
        item = rt.store.lookup(ref)["data"]
        assert item["gaps"]["incomplete_or_duplicate_participants"] == 1
        assert item["ranks"] == [2] and item["rank_inventory_supplied"]
        assert item["summary"]["rank_count"] == 1 and item["summary"]["cross_rank_links"] == 0
    assert item["replay_error_ms"] == 2 and item["delta_ms"] == -2
    specific = call(
        "profile", "query", graph="single", view="gaps", filters={"event": "p2:1", "all": True}
    )
    assert specific["rows"][0]["detail"]["missing"] == [7]


def test_critical_path_conflicting_step_is_not_receipted(call, tmp_path):
    path = tmp_path / "mixed.json"
    path.write_text(
        json.dumps(
            [
                dict(id="x", run="train", step="1", rank=2, ms=3),
                dict(id="y", run="train", step="2", rank=7, ms=4, after=["x"]),
            ]
        )
    )
    call("profile", "critical_path", input=path.name, error="mixed runs or steps")
    assert not call("research", "board")["profile"]
    query = dict(input=path.name, sources=[], measured_ms=10)
    path.write_text(json.dumps([dict(id="x", run="train", step=3, rank=2, ms=7)]))
    single = call("profile", "critical_path", **query)
    assert single["evidence"] == {"step": "3", "run": "train", "ranks": [2], "included_ranks": [2]}
    assert single["replay_error_ms"] == 3
    call("profile", "critical_path", **query, filters={"measured_ms": 11}, error="only once")


def test_candidate_path_receipt_scopes_counterfactual_and_parent(call, rt, tmp_path):
    for name, rank, ms in (("before", 2, 9), ("after", 7, 6)):
        graph = dict(
            events=[dict(id="x", ms=ms, rank=rank)],
            analysis=dict(run=name, ranks=[rank], step="14"),
        )
        (tmp_path / name).write_text(json.dumps(graph))
    result = call(
        "profile",
        "critical_path",
        input="before",
        candidate="after",
        filters={"measured_ms": 10},
        sources=[],
    )
    item = rt.store.lookup(result["ref"])["data"]
    assert item["duration_ms"] == 6 and item["parent_ms"] == 9
    assert item["run"] == "after" and item["ranks"] == [7]
    assert item["parent_scope"]["run"] == "before" and item["parent_scope"]["ranks"] == [2]
    assert item["counterfactual"] and item["replay_error_ms"] == 1 and item["delta_ms"] == -1


@pytest.mark.parametrize("supply", [True, False])
def test_sink_restricted_graph_reports_inventory_and_included_ranks(
    call, module, rt, tmp_path, supply
):
    ranks = list(range(16))
    rows = [dict(id=f"r{r}:0", rank=r, scope=f"r{r}", run="a", step="1", ms=r + 1) for r in ranks]
    graph = module("dependency_graph").assemble(
        rows, [], sinks=["r1:0"], ranks=ranks if supply else []
    )
    assert len(graph["events"]) == 1
    path = tmp_path / "single-sink.json"
    path.write_text(json.dumps(graph))
    result = call("profile", "critical_path", input=path.name, sources=[])
    receipt = rt.store.lookup(result["ref"])["data"]
    for source in (result["evidence"], receipt):
        assert source["ranks"] == ranks and source["included_ranks"] == [1]
        assert source["rank_inventory_supplied"] is supply
        assert source["run"] == "a" and source["step"] == "1"
        assert not source.get("partial_labels")
    assert receipt["summary"]["rank_count"] == 16
    assert receipt["summary"]["included_rank_count"] == 1
    assert receipt["summary"]["rank_inventory_supplied"] is supply


def test_partial_step_labels_do_not_identify_whole_dag(call, rt, tmp_path):
    path = tmp_path / "partial.json"
    path.write_text(
        json.dumps(
            [
                dict(id="x", run="train", step="3", rank=1, ms=2),
                dict(id="y", after=["x"], ms=7),
            ]
        )
    )
    result = call("profile", "critical_path", input=path.name, sources=[])
    assert result["duration_ms"] == 9
    receipt = rt.store.lookup(result["ref"])["data"]
    for source in (result["evidence"], receipt, receipt["summary"]):
        assert "run" not in source and "step" not in source
        assert source["partial_labels"] == {"run": 1, "step": 1, "rank": 1}
    assert receipt["gaps"]["partial_step_labels"] == 1


@pytest.mark.parametrize("bad", [False, -1, 1.0, "1"])
@pytest.mark.parametrize("where", ["row", "inventory"])
def test_reject_invalid_dag_rank(call, tmp_path, bad, where):
    # False and 0 compare equal in Python, so validation has to precede set conversion.
    rows = [dict(id="x", rank=0, ms=3), dict(id="y", rank=bad if where == "row" else 0, ms=4)]
    path = tmp_path / "bad.json"
    graph = dict(events=rows, analysis={"ranks": [0, bad]} if where == "inventory" else {})
    path.write_text(json.dumps(graph))
    call("profile", "critical_path", input=path.name, error="nonnegative integer rank")
    assert not call("research", "board")["profile"]
