"""Run local Worker-like writers with isolated scripts and an explicit shared file."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


def row(kind, key, links=None, expected=0, **data):
    return dict(kind=kind, id=key, data=data, expected=expected, links=links or {})


@pytest.fixture
def store(tool, tmp_path):
    options = ["--db", tmp_path / "search.sqlite", "--task", "test-run"]

    def invoke(*args, body=None, code=0):
        out = tool("records", *options, *args, stdin=json.dumps(body), code=code)
        return json.loads(out) if not code else None

    assert invoke("create")["revision"] == 0
    return invoke


def test_index_follows_original_versions_without_exposing_record_data(store, tool):
    def add(write_id, *items):
        return store("append", "--write-id", write_id, "--author", "agent", body=items)

    add("v1", row("point", "x", observed="raw data"))
    add("v2", row("point", "x", expected=1, observed="new data"),
        row("run", "y", links={"source": ["point/x@1"]}))
    index = store("history", "--index-only")
    assert index["revision"] == 2
    assert [r["ref"] for r in index["records"]] == ["point/x@1", "point/x@2", "run/y@1"]
    assert all(set(r) == {"kind", "ref", "revision", "links"} for r in index["records"])
    found = json.loads(tool("links", "run/y@1", "outgoing", stdin=json.dumps(index)))
    assert found["records"] == [index["records"][0]]
    assert store("snapshot", "--index-only", "--at", "1")["records"] == found["records"]
    assert store("snapshot", "--index-only", "--kind", "point")["records"] == [index["records"][1]]
    assert store("snapshot", "--at", "1")["records"][0]["data"] == {"observed": "raw data"}


def test_history_after_last_review_includes_other_writers_and_complete_batches(store):
    def put(author, write_id, *items):
        return store("append", "--write-id", write_id, "--author", author, body=items)

    put("owner", "start", row("run", "R"))
    seen = store("snapshot")["revision"]
    put("observer", "event", row("note", "N"), row("note", "M"))
    put("worker", "return", row("run", "R", expected=1))
    events = store("history", "--after", seen, "--index-only")
    assert [r["ref"] for r in events["records"]] == ["note/N@1", "note/M@1", "run/R@2"]
    assert events["revision"] == 3
    put("observer", "amend", row("note", "N", expected=1))
    assert store("history", "--after", seen, "--at", 3, "--index-only") == events
    delta = store("history", "--after", 3)
    assert [r["ref"] for r in delta["records"]] == ["note/N@2"]
    assert store("history", "--after", 4) == dict(task="test-run", revision=4, records=[])
    assert store("history", "--after", 0) == store("history")
    versions = store("history", "--kind", "run", "--id", "R")["records"]
    assert store("history", "--ref", "run/R@1")["records"] == versions[:1]
    assert store("history", "--ref", "run/R@1", "--after", 1)["records"] == []
    assert store("history", "--ref", "run/R@2", "--at", 2)["records"] == []
    assert store("history", "--ref", "run/R@2", "--index-only")["records"] == events["records"][-1:]
    assert store("history", "--ref", "run/R@3")["records"] == []
    store("snapshot", "--ref", "run/R@1", code=2)
    for args in [("-1",), ("5",), ("3", "--at", "2")]:
        store("history", "--after", *args, code=2)
    store("snapshot", "--after", 0, code=2)


def test_attach_json_preserves_exact_source_and_retry_identity(store, tmp_path):
    result = tmp_path / "result with spaces.json"
    raw = b'{"exits":[1,1],"elapsed":70.57,"missing":null}\n'
    result.write_bytes(raw)
    detail = tmp_path / "detail.json"
    detail.write_text('[false, "零"]', encoding="utf-8")
    args = [
        "append", "--write-id", "capture", "--author", "worker",
        "--attach-json", "observed", result, "--attach-json", "extra", detail,
    ]
    record = row("run", "trial", note="failed")
    original = store(*args, body=record)
    assert store(*args, body=record) == original
    result.write_bytes(raw + b" ")
    store(*args, body=record, code=2)
    result.unlink()
    snap = store("snapshot")
    assert snap["revision"] == 1
    data = snap["records"][0]["data"]
    assert data["note"] == "failed"
    assert data["observed"] == {
        "path": str(result),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "value": json.loads(raw),
    }
    assert data["extra"]["value"] == [False, "零"]


def test_attach_json_rejects_ambiguous_sources_atomically(store, tmp_path):
    path = tmp_path / "input.json"
    args = ["append", "--write-id", "w", "--author", "a", "--attach-json", "src", path]
    record = row("run", "trial")
    for text in ('{"outer":{"x":1,"x":2}}', 'NaN', '{'):
        path.write_text(text)
        store(*args, body=record, code=2)
    path.write_text("{}")
    store(*args, body=[record], code=2)
    store(*args, body=row("run", "trial", src=None), code=2)
    store(*args, "--attach-json", "src", path, body=record, code=2)
    link = tmp_path / "linked.json"
    link.symlink_to(path)
    store(*args, "--attach-json", "other", link, body=record, code=2)
    assert store("snapshot")["revision"] == 0


def test_three_workers_version_chain_and_cross_start_queries(tool, store):
    def put(author, key, *items):
        return store("append", "--write-id", key, "--author", author, body=items)

    put("main", "first", row("plan", "A", layout="one"), row("plan", "B", layout="two"))
    put("experiment", "capture", row("run", "trace", {"start": ["plan/A@1"]}, files=["rank7.json"]))
    put(
        "researcher-local",
        "finding",
        row("point", "X", {"evidence": ["run/trace@1"]}, hypothesis="late send"),
    )
    put(
        "researcher-joint",
        "variants",
        row(
            "plan",
            "C",
            {"parent": ["plan/A@1"], "points": ["point/X@1"]},
            priority="explore",
            custom={"anything": 1},
        ),
        row("plan", "D", {"parent": ["plan/B@1"], "points": ["point/X@1"]}, priority="deferred"),
        row("prediction", "C", {"plan": ["plan/C@1"]}, step_ms=20),
    )
    put(
        "experiment",
        "trial",
        row("run", "r1", {"plan": ["plan/C@1"], "estimate": ["prediction/C@1"]}, step_ms=26),
    )
    put(
        "researcher-joint",
        "new-evidence",
        row(
            "prediction", "C", {"plan": ["plan/C@1"], "basis": ["run/r1@1"]}, expected=1, step_ms=25
        ),
    )
    snap = store("snapshot")
    latest = store("snapshot", "--kind", "prediction", "--id", "C")["records"]
    assert len(latest) == 1 and latest[0]["data"]["step_ms"] == 25
    assert (
        store("snapshot", "--at", 4, "--kind", "prediction")["records"][0]["data"]["step_ms"] == 20
    )
    assert snap["revision"] == 6
    history = json.dumps(store("history"))

    def lookup(*args):
        return json.loads(tool("links", *args, stdin=history))

    upstream = lookup("run/r1@1", "outgoing")
    assert {r["ref"] for r in upstream["records"]} == {
        "prediction/C@1",
        "plan/C@1",
        "plan/A@1",
        "run/trace@1",
        "point/X@1",
    }
    assert lookup("plan/C@1", "shared", "--relation", "points")["shared"] == {
        "plan/D@1": ["point/X@1"]
    }
    assert [r["ref"] for r in lookup("point/X@1", "incoming", "--kind", "run")["records"]] == [
        "run/r1@1"
    ]
    assert len(lookup("point/X@1", "incoming", "--direct")["records"]) == 2
    assert store("snapshot") == snap
    tool("links", "run/r1@1", "outgoing", stdin=json.dumps(snap), code=2)


def test_exact_retry_stale_write_and_atomic_rollback(store):
    original = row("custom", "编号", x=1)
    args = ("append", "--write-id", "one", "--author", "a", "--if-revision", 0)
    receipt = store(*args, body=original)
    store(
        "append", "--write-id", "two", "--author", "a", body=row("custom", "编号", expected=1, x=3)
    )
    assert store(*args, body=original) == receipt
    store(*args, body=row("custom", "编号", x=99), code=2)
    store(
        "append",
        "--write-id",
        "three",
        "--author",
        "a",
        "--if-revision",
        1,
        body=row("memo", "note"),
        code=2,
    )
    for invalid in (
        original,
        row("bad", "link", {"any": ["custom/编号@3"]}),
        row("memo", "note"),
        row("bad", "x", loss=float("nan")),
    ):
        store(
            "append",
            "--write-id",
            "three",
            "--author",
            "b",
            body=[row("memo", "note"), invalid],
            code=2,
        )
    history = store("history")
    assert history["revision"] == 2 and [r["version"] for r in history["records"]] == [1, 2]
    store("snapshot", "--at", 3, code=2)
    store("create", code=2)


def test_task_bound_and_no_implicit_recreation(tool, tmp_path):
    path = tmp_path / "db"
    opts = ["--db", path, "--task", "a"]
    tool("records", *opts, "snapshot", code=2)
    assert not path.exists()
    tool("records", *opts, "create")
    tool("records", "--db", path, "--task", "b", "history", code=2)
    pointer = tmp_path / "alias"
    pointer.symlink_to(path)
    tool("records", "--db", pointer, "--task", "a", "snapshot", code=2)
    assert json.loads(tool("records", *opts, "snapshot"))["records"] == []


def test_concurrent_workers_no_lost_updates(module, tmp_path):
    records = module("records")
    db = Path(tmp_path / "db")
    records.create(db, "one")

    def save(i):
        records.append(db, "one", row("run", str(i)), write_id=str(i), author=str(i))
        try:
            records.append(
                db, "one", row("point", "shared", writer=i), write_id=f"w{i}", author=str(i)
            )
        except ValueError as exc:
            assert "version conflict" in str(exc)
            return 0
        return 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(save, range(10))) == 1
    result = records.read(db, "one")
    assert result["revision"] == 11
    assert len(result["records"]) == 11
