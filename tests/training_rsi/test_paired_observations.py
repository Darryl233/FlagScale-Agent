"""Pair names come from observations, including when one side has yet to arrive."""

import json

import pytest


def test_pending_second_control_is_not_substituted(tool, tmp_path):
    pairs = json.dumps([["a1", "b1"], ["b2", "a2"]])
    observed = [
        dict(id="b2", arm="B", ms=9, ref="run/b2@2"),
        dict(id="a1", arm="A", ms=12, ref="run/a1@2"),
        dict(id="b1", arm="B", ms=7, ref="run/b1@2"),
    ]
    path = tmp_path / "observed.json"

    def measure():
        path.write_text(json.dumps(observed))
        return json.loads(tool("paired_stats", "--observations", path, stdin=pairs))["pairs"]

    ab, ba = measure()
    assert ab["savings_ms"] == 5
    assert ba["missing"] == ["a2"] and ba["observations"] == [observed[0]]
    assert ba["savings_ms"] is None and ba["step_reduction_percent"] is None
    observed.append(dict(id="a2", arm="A", ms=8, ref="run/a2@3"))
    same, filled = measure()
    assert same == ab
    assert filled["observations"] == [observed[0], observed[3]]
    assert filled["missing"] == []
    assert filled["savings_ms"] == -1 and filled["step_reduction_percent"] == -12.5


def test_repeated_source_and_id_ambiguity(module):
    pair = module("paired_stats").by_id
    ids = [["a", "b"]]
    assert pair(ids, [])["pairs"][0]["missing"] == ["a", "b"]
    a = dict(id="a", arm="A", ms=10, ref="run/a@2")
    for other in [dict(a, id="b", arm="B"), dict(a, ref="run/a@3"), dict(a, id="b", ref="run/b@1")]:
        with pytest.raises(ValueError):
            pair(ids, [a, other])
