"""Bind an unverified, copied single-update summary without touching its graph."""

import hashlib
import json

import pytest

from .test_native import call as call
from .test_profile_step import needs_cpp, sample as sample
from .test_runtime import rt as rt
from flagscale_agent.react.training.analysis_tools import _copied_summary
from flagscale_agent.react.training.research_guard import ResearchGuard


@pytest.mark.parametrize(
    "change",
    [
        {"step": "other"},
        {"counterfactual": True},
        {"events": {"item": {"rank": 5, "idx": 0}}},
        {"events": {"item": {"rank": 0, "idx": 1}}},
        {"work": ["not-present"]},
        {"links": [{"src": "item", "dst": "absent"}]},
        {"connection": "oversize_labels", "work_idx": [0]},
    ],
)
def test_other_step_or_rank_cannot_be_spliced_into_a_copy(change):
    sample = dict(
        step="a",
        counterfactual=False,
        events={"item": {"rank": 0, "idx": 0}},
        work=["item"],
        links=[],
    )
    packet = dict(
        graph_id="same",
        events=1,
        run="trial",
        step="a",
        ranks=[0, 1],
        included_ranks=[0],
        replay=dict(graph_id="same", events=1, path_events=1, duration_ms=1, duration_ns=1000000),
        path_sample=sample,
    )
    assert _copied_summary(json.dumps(packet).encode())["path_sample"] == sample
    sample.update(change)
    with pytest.raises(ValueError, match="path_sample"):
        _copied_summary(json.dumps(packet).encode())
    packet["path_sample"] = dict(connection="oversize_labels", counterfactual=False, work_idx=[0])
    assert not _copied_summary(json.dumps(packet).encode())["graph_verified"]


@needs_cpp
def test_copied_replay_links_to_question_but_does_not_read_graph(call, rt, sample, tmp_path):
    for rank in (2, 7):
        with sample(rank):
            pass
    call("profile", "step", input="batch", output="origin", ranks=[2, 7], measured_ms=12)
    directory = tmp_path / "origin"
    raw = (directory / "summary.json").read_bytes()
    directory.rename(tmp_path / "unreachable")
    q = rt.store.record("main", "question", "gap", {"question": "Who waits?"})
    dest = tmp_path / "copied.json"
    dest.write_bytes(raw)
    result = call("profile", "summary", input="copied.json", sources=[q])
    receipt = rt.store.lookup(result["ref"])
    assert receipt["links"]["input"] == [q]
    data = receipt["data"]
    assert data["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert data["output"] == "copied.json" and "graph" not in result and "replay_dir" not in result
    assert data["path_sample"] == json.loads(raw)["path_sample"]
    assert data["labeled_layers"] == result["labeled_layers"] == 2
    assert set(result["sampled_scope_ns"]) == {"2", "7"}
    assert data["sampled_rank_spans_ns"]["count"] == 2
    assert data["duration_ms"] == 11 and data["delta_ms"] == -1 and data["ranks"] == [2, 7]
    assert result["graph_verified"] is data["summary"]["graph_verified"] is False
    guard = ResearchGuard(rt, None, lambda: "")
    packet = guard.packet(rt.store.heads("main"), "profile", focus=[result["ref"]])
    assert packet["evidence"][result["ref"]]["observed"]["graph_verified"] is False
    assert packet["evidence"][result["ref"]]["observed"]["labeled_layers"] == 2
    assert result == call("profile", "summary", input="copied.json", sources=[q])
    assert len(call("research", "board")["profile"]) == 2


@pytest.mark.parametrize("count", [-1, 4, True, "3", None])
def test_invalid_layer_count_is_rejected(count):
    timing = dict(graph_id="g", events=3, path_events=1, duration_ms=1, duration_ns=1000000)
    data = dict(graph_id="g", events=3, run="run", step=0, ranks=[0], replay=timing)
    assert "labeled_layers" not in _copied_summary(json.dumps(data).encode())
    data["labeled_layers"] = count
    with pytest.raises(ValueError, match="labeled_layers"):
        _copied_summary(json.dumps(data).encode())


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"graph_id": "mismatch"}, "inconsistent"),
        ({"events": 4}, "inconsistent"),
        ({"path_events": True}, "inconsistent"),
        ({"duration_ns": 24000}, "duration"),
        ({"delta_ms": 1}, "delta_ms"),
        ({"replay_error_ms": 2}, "delta_ms"),
    ],
)
def test_inconsistent_copy_creates_no_receipt(call, tmp_path, change, reason):
    timing = dict(
        graph_id="same",
        events=3,
        path_events=1,
        duration_ms=1,
        duration_ns=1000000,
        measured_parent_ms=2,
        delta_ms=-1,
        replay_error_ms=1,
    )
    timing.update(change)
    data = dict(graph_id="same", events=3, run="run", step=0, ranks=[0], replay=timing)
    (tmp_path / "s.json").write_text(json.dumps(data))
    call("profile", "summary", input="s.json", error=reason)
    assert not call("research", "board")["profile"]


@pytest.mark.parametrize("spans", [{"0": False}, {"1": 3}, {"0": -1}, {}, [], {"0": "5"}])
def test_rank_local_duration_must_match_inventory(spans):
    timing = dict(graph_id="g", events=3, path_events=1, duration_ms=1, duration_ns=1000000)
    data = dict(
        graph_id="g", events=3, run="run", step=0, ranks=[0], replay=timing, sampled_scope_ns=spans
    )
    with pytest.raises(ValueError, match="sampled_scope_ns"):
        _copied_summary(json.dumps(data).encode())
