"""Synthetic work edges and explicit cross-rank milestones, never measured wait times."""

import json
from base64 import urlsafe_b64encode

from .test_native import call as call
from .test_parallel_profile import example, replay as replay
from .test_profile_step import needs_cpp, sample as sample
from .test_runtime import rt as rt


@needs_cpp
def test_profile_step_sample_retains_direct_labels_and_follows_connectors(
    sample, call, rt, tmp_path
):
    for rank in (2, 7):
        with sample(rank):
            pass
        path = tmp_path / f"batch/rank-{rank}/trace.json"
        trace = json.loads(path.read_bytes())
        rows = trace["traceEvents"]
        if rank == 2:
            mark = dict(on="device", layer="block.3", microbatch=5, phase="forward")
            tag = "training-rsi:v1:" + urlsafe_b64encode(json.dumps(mark).encode()).decode()
            rows.append(dict(cat="user_annotation", name=tag, ph="X", ts=8, dur=7, pid=1, tid=3))
        else:
            rows[-1]["args"].update(microbatch=0, phase="optimizer")
            rows[-1]["name"] = "K" * 4000
        path.write_text(json.dumps(trace))

    result = call(
        "profile",
        "step",
        input="batch",
        output="observed",
        ranks=[2, 7],
        measured_ms=12,
        sources=[],
    )
    data = rt.store.lookup(result["ref"])["data"]
    observed = result["path_sample"]
    assert observed == data["path_sample"]
    assert observed["step"] == "17" and not observed["counterfactual"]
    assert result["step"] == data["step"] == "17"
    assert observed["work"] == ["r2:2", "r7:4"]
    assert [(r["src"], r["dst"], r["kind"], r["boundary"]) for r in observed["links"]] == [
        ("r2:2", "r2:4", "after", "finish_start"),
        ("r2:4", "r7:2", "collective", "start_finish"),
        ("r7:2", "r7:4", "after", "finish_start"),
    ]
    events = observed["events"]
    assert events["r2:2"]["phase"] == "forward" and events["r2:2"]["microbatch"] == 5
    assert events["r7:4"]["phase"] == "optimizer" and events["r7:4"]["microbatch"] == "0"
    assert events["r7:2"]["rank"] == 7 and events["r7:2"]["kernel"] == "collect"
    assert set(events["r7:2"]["missing"]) == {"phase", "microbatch", "layer"}
    assert events["r7:2"]["replay_finish_ns"] == 8_000_000
    assert "model" in observed["scope"]
    assert len(json.dumps(observed)) < 2000
    matching = call(
        "profile",
        "events",
        graph=result["graph"],
        filters=dict(idx=events["r7:4"]["idx"], all=True),
    )
    assert matching["rows"][0]["name"] == "K" * 4000
    assert matching["graph_id"] == result["graph_id"]
    links = call(
        "profile",
        "query",
        view="links",
        graph=result["graph"],
        replay=result["replay_dir"],
        filters=dict(event="r7:4", direction="up", depth=2, all=True),
    )
    assert any(edge["src"] == "r2:4" and edge["dst"] == "r7:2" for edge in links["rows"])


def test_counterfactual_does_not_assign_unrelated_collective(tool, tmp_path, replay):
    _, _, args = example(tool, tmp_path)
    graph = tmp_path / "graph"
    tool("parallel_graph", *args, "--output", graph)
    alt = tmp_path / "alternative"
    replay(graph, alt, "--sink", 2)
    overview = json.loads(tool("profile_query", graph, "overview", "--replay", alt))
    assert overview["cross_rank_links"] == 2
    sample = overview["path_sample"]
    assert sample["work"] == ["p2:2"] and sample["links"] == []
    assert sample["events"]["p2:2"]["rank"] == 2
    assert set(sample["events"]) == {"p2:2"}


@needs_cpp
def test_replay_warns_on_conflicting_labels_and_bounds_oversize_ids(call, tmp_path, rt):
    path = tmp_path / "trace"
    for name, key in (("conflict", "a:0"), ("huge", "a:" + "x" * 5000)):
        path.write_text(
            json.dumps(
                [
                    dict(
                        id=key,
                        scope="a",
                        run="one",
                        rank=4,
                        step="90",
                        name="matmul",
                        category="kernel",
                        start_ns=123,
                        duration_ns=100,
                        phase="forward",
                        evidence={"phase": "backward", "pipeline": None},
                    )
                ]
            )
        )
        call("profile", "build", shards=[[str(path)]], output=name)
        r = call(
            "profile",
            "replay",
            graph=name,
            output=name + "-out",
            options=["--cost-ns", "0", "80"],
            sources=[],
        )
        data = rt.store.lookup(r["ref"])["data"]
        one = r["path_sample"]
        assert one == data["path_sample"] and one["counterfactual"]
        if name == "conflict":
            event = one["events"][key]
            assert "phase" not in event and event["conflicting"] == ["phase"]
            assert event["replay_cost_ns"] == 80
        else:
            assert one["work_idx"] == [0] and len(json.dumps(one)) < 500


def test_indirect_transition_does_not_claim_a_direct_edge(tool, replay, tmp_path):
    # A remote finish can supersede local work. The work list skips the middle
    # rank, but the graph contains no direct rank 2 -> rank 7 edge.
    shards = []
    for rank, duration in ((2, 8), (4, 1), (7, 3)):
        f = tmp_path / f"r{rank}.json"
        f.write_text(
            json.dumps(
                [
                    dict(
                        id=f"r{rank}:0",
                        scope=f"r{rank}",
                        run="one",
                        step="17",
                        rank=rank,
                        name="matmul",
                        category="kernel",
                        start_ns=0,
                        duration_ns=duration,
                    )
                ]
            )
        )
        shards.extend(["--shard", f])
    report = tmp_path / "bridge"
    report.write_text(
        json.dumps(
            dict(
                source="example",
                gaps=[],
                links=[
                    dict(src="r2:0", dst="r4:0", kind="bridge", boundary="finish_finish"),
                    dict(src="r4:0", dst="r7:0", kind="bridge", boundary="finish_start"),
                ],
            )
        )
    )
    graph = tmp_path / "graph"
    out = tmp_path / "out"
    tool("parallel_graph", *shards, "--report", report, "--allow-unbound", "--output", graph)
    replay(graph, out)
    result = json.loads(tool("profile_query", graph, "overview", "--replay", out))["path_sample"]
    assert result["work"] == ["r2:0", "r7:0"]
    assert result["links"] == [] and result["connection"] == "no_short_witness"
