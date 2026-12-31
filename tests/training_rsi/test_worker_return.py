"""Receipt projections only. No live workers or training processes."""

from types import SimpleNamespace

from .test_research_loop import call, packet
from .test_runtime import rt as rt
from flagscale_agent.react.multi_agent.contract import Contract
from flagscale_agent.react.multi_agent.report_result import ReportResultTool
from flagscale_agent.react.training.runtime import TrainingRuntime


def test_native_return_links_the_delegated_version_without_injecting_the_claim(rt, monkeypatch):
    first = call(rt, "question", id="delay", data={"question": "which rank?"})["ref"]
    path = rt.store.root / "search" / "return.md"
    contract = Contract.build(
        goal="inspect trace",
        constraints=dict(
            role="attribution", investigation="trace", sources=[first], writable=[str(path.parent)]
        ),
        acceptance=[{"check": "test -s return.md"}],
        output_ptr=str(path),
    )
    rt.child_env(contract)
    rt.ledger.create(contract)
    rt.ledger.transition(contract.id, "RUNNING")
    packet(rt)
    latest = call(rt, "question", id="delay", expected=1, data={"status": "open"})["ref"]
    packet(rt)
    claim = "unverified latency " * 500
    path.write_text("the artifact is not a receipt", encoding="utf-8")
    with monkeypatch.context() as worker:
        worker.setenv("FLAGSCALE_TASK_ID", contract.id)
        assert "REPORTED" in ReportResultTool(ledger=rt.ledger).execute(
            summary=claim, files_written=[str(path)], claim={"goal_met": True}
        )
    for status in ("REPORTED", "DONE"):
        if status == "DONE":
            rt.ledger.transition(contract.id, status)
        body = packet(rt)
        [(ref, _, links, info)] = body["new"]
        assert links == {"input": [f"delegation/{contract.id}@1"]}
        assert info["status"] == status and info["output"] == str(path)
        assert info["question_inputs"] == [first]
        assert info["revised_questions"] == {first: latest}
        assert info["unverified_self_report"] is True
        assert "unverified latency" not in str(body) and "the artifact" not in str(body)
        query = info["read_only_query"].copy()
        assert query.pop("tool") == "research" and query["ref"] == ref
        saved = call(rt, **query)["data"]
        assert saved["self_report"] == claim.strip()
        assert set(saved) == {"status", "output", "transitions", "self_report"}
        assert not rt.deliver([])
    compact = rt.summary(compact=True)
    assert [item[-1] for item in compact["latest"] if item[0] == ref] == [info]
    assert call(rt, "questions")[latest]["status"] == "open"


def test_no_question_by_shared_input_or_mismatched_worker_and_no_cross_worker_claim(
    rt, monkeypatch
):
    s = rt.store
    raw = s.record("main", "evidence", "trace", {})
    q = s.record("main", "question", "target", {}, sources=[raw], issue="target")
    s.delegate("a", dict(role="researcher", investigation="target", sources=[raw]), "inspect")
    s.delegate("b", dict(role="experiment", investigation="target", sources=[q]), "test")
    a, b = "delegation/a@1", "delegation/b@1"
    packet(rt)
    for name, inputs in (("a", [a]), ("wrong", [b]), ("b", [a, b])):
        s.record(
            "runtime",
            "worker",
            name,
            {"status": "DONE", "self_report": "unverified"},
            sources=inputs,
        )
    for ref, _, _, info in packet(rt)["new"]:
        assert info["read_only_query"]["ref"] == ref
        assert "question_inputs" not in info
    # A common source can route the receipt to two investigations. It does
    # not authorize forwarding the other investigation's artifact or claim.
    s.delegate("private", dict(role="researcher", investigation="other", sources=[q]), "private")
    private = s.record(
        "runtime",
        "worker",
        "private",
        {"status": "DONE", "output": "other-result", "self_report": "unverified assertion"},
        sources=["delegation/private@1"],
    )
    successor = SimpleNamespace(
        id="next",
        goal="continue",
        constraints=dict(role="researcher", investigation="target", sources=[q]),
    )
    for name, value in rt.child_env(successor).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", successor.id)
    reader = TrainingRuntime(s.root / successor.id)
    for data in (packet(reader), reader.summary(compact=True)):
        assert private in str(data)
        assert "question_inputs" not in str(data) and "unverified" not in str(data)
        assert "other-result" not in str(data)


def test_coalesced_receipt_does_not_transfer_an_old_claim_or_expand_the_path(rt):
    s = rt.store
    q = s.record("main", "issue", "x", {"question": "is there a trace?"})
    s.delegate("w", dict(role="researcher", investigation="x", sources=[q]), "return")
    links = ["delegation/w@1"]
    s.record("runtime", "worker", "w", {"status": "REPORTED", "self_report": "old"}, sources=links)
    path = "/output/" * 100
    current = s.record(
        "runtime", "worker", "w", {"status": "DONE", "output": path}, expected=1, sources=links
    )
    body = packet(rt)
    [(ref, _, _, info)] = [r for r in body["new"] if r[0].startswith("worker/")]
    assert ref == current and info["question_inputs"] == [q]
    assert "unverified_self_report" not in info and "revised_questions" not in info
    assert info["truncated"] and path not in str(body)
    assert info["read_only_query"]["ref"] == current
    assert s.lookup(current)["data"]["output"] == path
