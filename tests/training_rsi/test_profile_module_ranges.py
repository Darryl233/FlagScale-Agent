"""A layer association requires a real launch. Never change the cost or the dependency DAG."""

import json
from base64 import urlsafe_b64encode
from contextlib import nullcontext

import pytest

from .test_native import call as call, rt as rt
from .test_profile_step import needs_cpp, sample as sample


def tag(layer):
    raw = json.dumps(dict(on="module", layer=layer)).encode()
    return "training-rsi:v1:" + urlsafe_b64encode(raw).decode()


@needs_cpp
def test_same_rank_multi_launch_binding_keeps_replay(sample, call, tmp_path):
    for rank in (2, 7):
        with sample(rank):
            pass
        path = tmp_path / f"batch/rank-{rank}/trace.json"
        raw = json.loads(path.read_bytes())
        rows = raw["traceEvents"]
        for row in rows:
            row.get("args", {}).pop("layer", None)
        rows.append(
            dict(
                cat="user_annotation",
                name=tag(f"block.{rank}"),
                pid=1,
                tid=3,
                ph="X",
                ts=10,
                dur=23,
            )
        )
        path.write_text(json.dumps(raw))
    result = call("profile", "step", input="batch", output="analysis", ranks=[2, 7])
    assert result["labeled_layers"] == 4
    assert result["replay"]["duration_ms"] == 11
    assert result["path_sample"]["work"] == ["r2:2", "r7:4"]
    selected = call(
        "profile",
        "events",
        graph=result["graph"],
        replay=result["replay_dir"],
        filters=dict(layer=["block.2"], all=True),
    )["rows"]
    assert {r["id"] for r in selected} == {"r2:2", "r2:4"}
    for row in selected:
        assert row["detail"]["evidence"]["module_binding"] == dict(
            marker="r2:5", launch=f"r2:{int(row['id'][-1]) - 1}"
        )
        assert row["phase"] is None and row["microbatch"] is None


def test_require_unique_enclosed_launch_and_distinct_scope(module):
    def event(key, cat, ts=10, dur=4, corr=None, thread=2, name="work"):
        return dict(
            id=key,
            category=cat,
            name=name,
            start_ns=ts,
            duration_ns=dur,
            correlation=corr,
            pid=1,
            tid=thread,
        )

    def launch(i, **fields):
        return event("l" + str(i), "cuda_runtime", corr=str(i), **fields)

    def gpu(i, **fields):
        return event("g" + str(i), "kernel", corr=str(i), **fields)

    events = [
        event("m", "user_annotation", ts=10, dur=10, name=tag("A")),
        event("n", "user_annotation", ts=14, dur=6, name=tag("B")),
        launch(1),
        launch(2, thread=3),
        launch(3, ts=8),
        launch(4, ts=14),
        launch(5, ts=17),
        launch(6),
        launch(7),
        launch(8),
        launch(9),
        launch(10),
        launch(11),
        event("other", "cuda_driver", ts=30, corr="6"),
        event("mixed", "gpu_memcpy", ts=25, corr="7"),
        *[gpu(i, ts=100 + i) for i in range(1, 11)],
        gpu(11, ts=9),
    ]
    records = {x["id"]: x for x in events}
    records["g9"]["layer"] = "already"
    records["l10"]["pid"] = None
    module("trace_events").annotate(events, {"g8": {"layer": "explicit"}})
    assert records["g1"]["evidence"] == dict(
        layer="A", module_binding=dict(marker="m", launch="l1")
    )
    assert records["g4"]["gap"] == "ambiguous_module_scope"
    assert records["g9"]["layer"] == "already"
    assert records["g8"]["evidence"] == dict(layer="explicit")
    assert all("evidence" not in records["g" + str(i)] for i in (2, 3, 4, 5, 6, 7, 9, 10, 11))
    assert "evidence" not in records["mixed"]


def test_restore_instance_and_class_methods_on_failure(module, monkeypatch):
    markers = module("trace_markers")
    observations = []
    monkeypatch.setitem(
        markers.module_ranges.__wrapped__.__globals__,
        "mark",
        lambda **d: observations.append(d) or nullcontext(),
    )

    class Block:
        def forward(self, x):
            return x + 1

    one, two = Block(), Block()

    def original(x):
        return x * 2

    two.forward = original
    with pytest.raises(RuntimeError, match="training interrupted"):
        with markers.module_ranges({"one": one, "two": two}) as counts:
            assert two.forward(one.forward(2)) == 6
            assert counts == {"one": 1, "two": 1}
            raise RuntimeError("training interrupted")
    assert observations == [dict(on="module", layer="one"), dict(on="module", layer="two")]
    assert "forward" not in vars(one) and two.forward is original
    with pytest.raises(ValueError, match="distinct"):
        with markers.module_ranges({"one": one, "again": one}):
            pytest.fail("unexpected entry")
    assert "forward" not in vars(one)


def test_wrap_step_reads_only_sampled_module_and_preserves_unknowns(module, monkeypatch, tmp_path):
    from .test_profile_step import synthetic_rank

    markers = module("trace_markers")
    observed = []
    monkeypatch.setitem(markers.profile_step.__wrapped__.__globals__, "capture", synthetic_rank)
    monkeypatch.setitem(
        markers.profile_step.__wrapped__.__globals__, "mark", lambda **d: nullcontext()
    )

    class Block:
        def forward(self, x):
            return x * 2

    block = Block()
    step = markers.wrap_step(
        lambda b, i: b.forward(i),
        directory=tmp_path / "only",
        run="test",
        rank=2,
        ranks=[2],
        activities=[],
        defer=True,
        read_step=lambda b, i: i,
        target_step=17,
        read_modules=lambda b, i: observed.append(i) or {"live": b, "idle": Block()},
    )
    assert step(block, 16) == 32 and not observed
    assert step(block, 17) == 34 and observed == [17]
    assert "forward" not in vars(block)
    ready = json.loads((tmp_path / "only/rank-2/ready.json").read_text())
    assert ready["module_calls"] == {"live": 1, "idle": 0}
    assert ready["sampled_scope_ns"] >= 0
