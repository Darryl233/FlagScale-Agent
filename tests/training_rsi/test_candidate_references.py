"""Native research receipts distinguish an optional relation from a broken reference."""

import pytest

from .test_native import call as call
from .test_runtime import rt as rt
from flagscale_agent.react.training.tools import Research


def test_candidate_without_points_preserves_an_arbitrary_implementation(call, rt):
    data = {"summary": "independent trial", "changes": {"implementation": "overlay.py"}}
    written = call("research", "candidate", id="independent", data=data)
    row = rt.store.lookup(written["ref"])
    assert row["data"] == data and row["links"] == {}
    schema = Research.parameters["properties"]["data"]
    assert "points 可选" in schema["description"] and "point/" in schema["description"]
    assert "points" not in schema.get("required", [])


@pytest.mark.parametrize("action", ["candidate", "record"])
def test_missing_point_rolls_back_until_explicit_candidate_retry(call, rt, action):
    data = {"title": "trial", "changes": [{"patch": "variant"}], "points": ["point/overhead@1"]}
    fields = dict(id="trial", data=data, investigation="timing", write_id="proposal")
    if action == "record":
        fields["kind"] = "candidate"
    error = call("research", action, **fields, error="missing reference point/overhead@1")
    assert "未写入" in error and "data.points" in error and "重试" in error
    assert not rt.store.heads("main") and not rt.store.heads("timing")
    point = call("research", "point", id="overhead", data={"title": "investigate"})
    assert point["ref"] == data["points"][0] and not rt.store.history("candidate/trial")
    saved = call("research", action, **fields)
    assert saved["ref"] == "candidate/trial@1"
    assert rt.store.lookup(saved["ref"])["links"]["input"] == [point["ref"]]
    assert call("research", action, **fields)["ref"] == saved["ref"]


def test_missing_nonpoint_source_and_failed_revision_keep_original_candidate(call, rt):
    initial = call("research", "candidate", id="old", data={"title": "old", "changes": "v1"})
    update = dict(
        id="old",
        data={"title": "new", "changes": "v2"},
        expected=1,
        sources=["evidence/late@1"],
    )
    error = call("research", "candidate", **update, error="missing reference evidence/late@1")
    assert "未写入" in error and "重试" in error and "data.points" not in error
    assert rt.store.current("candidate/old") == initial["ref"]
    call("research", "record", kind="evidence", id="late", data={"summary": "received"})
    assert call("research", "candidate", **update)["ref"] == "candidate/old@2"
    conflict = call("research", "candidate", **update, error="version conflict")
    assert "missing reference" not in conflict


def test_invalid_point_kind_still_fails_validation(call):
    call(
        "research",
        "candidate",
        id="bad",
        data={"title": "bad", "changes": "delta", "points": ["evidence/e@1"]},
        error="data.points: expected point/id@version",
    )
