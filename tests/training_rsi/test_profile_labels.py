"""Stage labels are explicit event evidence. Missing and conflicting labels stay unassigned."""

import json
from base64 import urlsafe_b64encode

from .test_native import call as call, rt as rt
from .test_profile_step import needs_cpp, sample as sample


@needs_cpp
def test_stage_and_microbatch_on_replayed_path(sample, call, tmp_path, tool):
    for rank in (2, 7):
        with sample(rank):
            pass
        path = tmp_path / f"batch/rank-{rank}/trace.json"
        data = json.loads(path.read_bytes())
        rows = data["traceEvents"]
        if rank == 2:
            spec = dict(on="device", phase="forward", microbatch=0)
            name = "training-rsi:v1:" + urlsafe_b64encode(json.dumps(spec).encode()).decode()
            rows.append(dict(cat="user_annotation", name=name, ph="X", ts=8, dur=7, pid=1, tid=3))
        else:
            rows[-1]["args"].update(phase="forward", microbatch="0")
        path.write_text(json.dumps(data))

    result = call("profile", "step", input="batch", output="analysis", ranks=[2, 7])
    graph, replay = result["graph"], result["replay_dir"]
    selected = dict(path=True, phase="forward", microbatch=0, all=True)
    chain = call(
        "profile", "events", graph=graph, replay=replay, filters=dict(selected, sort="position")
    )
    assert [r["id"] for r in chain["rows"]] == result["path_sample"]["work"]
    assert [(r["phase"], r["microbatch"]) for r in chain["rows"]] == [("forward", "0")] * 2
    grouped = call(
        "profile",
        "query",
        view="group",
        graph=graph,
        replay=replay,
        filters=dict(selected, by=["phase", "microbatch"]),
        workers=2,
    )
    assert grouped["rows"] == [
        dict(
            phase="forward",
            microbatch="0",
            count=2,
            sum_ns=11_000_000,
            min_ns=3_000_000,
            max_ns=8_000_000,
        )
    ]
    raw = tool(
        "profile_query",
        graph,
        "group",
        "--replay",
        replay,
        "--path",
        "--phase",
        "forward",
        "--microbatch",
        0,
        "--by",
        "phase",
        "microbatch",
        "--all",
    )
    assert json.loads(raw)["rows"] == grouped["rows"]


def test_pipeline_labels_conflicts_and_missing_stay_distinct(tmp_path, call):
    labels = [
        dict(phase="fwd", microbatch=0),
        dict(evidence=dict(pipeline=dict(phase="fwd", microbatch="0"))),
        dict(evidence=dict(phase="back", microbatch=1), microbatch="1"),
        {},
        dict(phase="fwd", microbatch=0, evidence=dict(phase="back", microbatch=1)),
        dict(phase="fwd", microbatch=False),
    ]
    rows = [
        dict(
            id=f"r1:{i}",
            scope="r1",
            run="a",
            rank=1,
            step="1",
            name="matmul",
            category="kernel",
            start_ns=i,
            duration_ns=1,
            **label,
        )
        for i, label in enumerate(labels)
    ]
    (tmp_path / "shard").write_text(json.dumps(rows))
    call("profile", "build", shards=[["shard"]], output="graph")

    def query(view, **filters):
        return call(
            "profile", "query", view=view, graph="graph", filters=dict(all=True, **filters)
        )["rows"]

    groups = query("group", by=["microbatch"], sort="microbatch")
    assert [(r["microbatch"], r["count"]) for r in groups] == [(None, 3), ("0", 2), ("1", 1)]
    found = query("events", phase=["fwd", "back"], microbatch=[0, 1])
    assert [r["idx"] for r in found] == [0, 1, 2]
    assert [r["idx"] for r in query("events", phase="back", microbatch="0")] == []
    missing, conflict, malformed = query("events", idx=[3, 4, 5])
    assert missing["microbatch"] is None and "conflicting" not in missing
    assert conflict["phase"] is None and conflict["microbatch"] is None
    assert conflict["conflicting"] == ["phase", "microbatch"]
    assert conflict["detail"]["evidence"]["microbatch"] == 1
    assert malformed["microbatch"] is None and malformed["phase"] == "fwd"
    for value in (False, [0, False], [], None):
        call(
            "profile",
            "events",
            graph="graph",
            filters=dict(microbatch=value, all=True),
            error="nonempty microbatch",
        )
