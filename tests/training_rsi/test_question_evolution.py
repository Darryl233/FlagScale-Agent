"""The agent chooses the hypothesis and topology. The ledger preserves its meaning."""

import json

import pytest

from . import test_continuity as sessions
from .test_research_loop import call
from .test_runtime import rt as rt
from flagscale_agent.react.training import focus
from flagscale_agent.react.training.tools import Research

study = sessions.study
flow = sessions.flow


def question(rt, key, **data):
    return call(rt, "question", id=key, data=data)["ref"]


def view(rt, ref):
    return call(rt, "questions", ref=ref)


def revise(rt, ref, **changes):
    return call(rt, "evolve", ref=ref, data=changes)["ref"]


def example(rt):
    trace = rt.store.record("main", "evidence", "events", {"summary": "same microbatch"})
    q = question(
        rt,
        "tail",
        question="Why does rank 2 arrive late?",
        status="investigating",
        problem={
            "levels": ["distributed"],
            "scope": "same group and microbatch",
            "expectation": "aligned producers",
            "observation": "rank 2 arrives last",
            "gap": "late producer",
            "potential": "depends on join",
            "hypotheses": {
                "volume": {"claim": "more tokens", "prediction": "equalize work"},
                "shape": {"claim": "GEMM shape", "evidence": [trace]},
            },
        },
    )
    return trace, q


def test_agent_chosen_split_link_merge_and_retraction(rt):
    trace, root = example(rt)
    route = question(rt, "balance", question="extra routing?", relations={"split_from": [root]})
    shape = question(
        rt, "gemm", question="tail tiles?", relations={"split_from": [root], "related_to": [route]}
    )
    common = question(
        rt,
        "joint",
        question="Does skew produce both effects?",
        relations={"merged_from": [route, shape]},
        problem={
            "levels": ["model", "kernel"],
            "hypotheses": {
                "skew": {
                    "prediction": "both respond to regrouping",
                    "test": "replay matched shapes",
                }
            },
        },
        gaps=["unexplained pipeline bubble"],
    )
    assert view(rt, root)["data"]["status"] == "investigating"
    assert {e["origin"] for e in view(rt, root)["relations"]} == {route, shape}
    assert {e["relation"] for e in view(rt, route)["relations"]} == {
        "split_from",
        "related_to",
        "merged_from",
    }
    assert set(view(rt, common)["sources"]) == {route, shape}
    assert view(rt, shape)["data"]["question"] == "tail tiles?"
    duplicate = question(rt, "same_input", problem={"evidence": [trace]})
    assert view(rt, duplicate)["relations"] == []
    second = revise(rt, route, judgment="input skew disproved")
    report = view(rt, common)
    assert report["changed_sources"] == {route: second}
    assert {e["target"]: e["target_current"] for e in report["relations"]} == {
        route: second,
        shape: shape,
    }
    assert view(rt, second)["data"]["relations"] == {"split_from": [root]}
    revised = revise(
        rt,
        common,
        relations={"merged_from": None, "related_to": [second, shape]},
        reason="shared cause failed",
        status="separate hypotheses",
    )
    now = view(rt, revised)
    assert now["data"]["gaps"] == ["unexplained pipeline bubble"]
    assert now["changed_sources"] == {}
    assert {e["relation"] for e in now["relations"]} == {"related_to"}
    assert now["timeline"][0]["relations"] == {"merged_from": [route, shape]}
    assert view(rt, common)["current"] == revised
    assert view(rt, common)["data"]["relations"] == {"merged_from": [route, shape]}
    assert not rt.store.history("workflow/research")


def test_partial_revision_counterevidence_pause_and_reopen(rt):
    trace, q = example(rt)
    counter = rt.store.record("main", "evidence", "equal", {"summary": "token counts match"})
    changes = {
        "problem": {
            "levels": ["distributed", "model", "kernel"],
            "hypotheses": {
                "volume": {"counterevidence": [counter], "result": "weakened"},
                "shape": {"test": "scan matched shapes"},
            },
        }
    }
    result = call(rt, "evolve", ref=q, data=changes, write_id="once")
    revised = result["ref"]
    assert call(rt, "evolve", ref=q, data=changes, write_id="once") == result
    assert "version conflict" in Research(rt).execute("evolve", ref=q, data={"status": "closed"})
    paused = revise(
        rt, revised, status="deferred", reason="no exposed time", revisit="larger group"
    )
    reopened = revise(rt, paused, status="reopened", reason="new group", revisit=None)
    data = view(rt, reopened)
    assert data["data"]["investigation"] == "tail"
    assert len(data["timeline"]) == 4 and data["timeline"][2]["revisit"] == "larger group"
    assert "revisit" not in data["data"]
    problem = data["data"]["problem"]
    assert set(data["sources"]) == {paused, counter, trace}
    assert problem["hypotheses"]["volume"]["prediction"] == "equalize work"
    assert problem["hypotheses"]["shape"]["evidence"] == [trace]
    assert view(rt, q)["data"]["problem"]["levels"] == ["distributed"]
    assert call(rt, "board")["question"][0]["problem"] == problem
    assert call(rt, "handoff", investigation="tail")["questions"][reopened]["problem"] == problem
    assert call(rt, "questions")[reopened]["problem"] == problem
    changed = rt.store.record("main", "evidence", "events", {"summary": "revised"}, expected=1)
    assert view(rt, reopened)["changed_sources"] == {trace: changed}
    final = revise(rt, reopened, problem={"hypotheses": {"shape": None}})
    assert trace not in view(rt, final)["sources"] and counter in view(rt, final)["sources"]
    timeline = view(rt, final)["timeline"]
    assert timeline[0]["hypothesis_changes"] == {"added": ["shape", "volume"]}
    assert timeline[1]["hypothesis_changes"] == {"updated": ["shape", "volume"]}
    assert "hypothesis_changes" not in timeline[2]
    assert timeline[-1]["hypothesis_changes"] == {"removed": ["shape"]}


def test_worker_contract_sustains_one_problem_across_revisions_and_feedback(
    study, tmp_path, monkeypatch
):
    rt = study.rt
    trace, q = example(rt)
    first = sessions.launch(
        study, monkeypatch, tmp_path, goal="why?", investigation="tail", sources=[q]
    )
    initial = sessions.receive(first)["records"][q]
    assert initial["problem"]["gap"] == "late producer"
    assert "hypotheses" not in initial["problem"]
    assert initial["read_only_query"] == {"tool": "research", "action": "questions", "ref": q}
    next_ref = revise(
        first, q, problem={"hypotheses": {"skew": {"claim": "private detail " * 1000}}}
    )
    updated = revise(first, next_ref, status="pending", next_test="run joint probe")
    worker = sessions.send(first, outputs=[updated], watch=[updated])
    assert "revised_inputs" not in focus.card(rt.store, worker)
    result = sessions.outcome(rt.store, "feedback", [updated])
    sessions.update(study, worker, result)
    assert len(study.tools.calls) == 2
    second = sessions.launch(study, monkeypatch, tmp_path)
    received = sessions.receive(second)
    assert received["investigation"] == "tail" and result in received["experimental_feedback"]
    assert "private detail" not in json.dumps(received)
    assert received["handoffs"][0]["questions"][updated]["problem"]["hypothesis_count"] == 3
    assert len(view(second, updated)["timeline"]) == 3
    assert "private detail" in json.dumps(view(second, updated))
    assert second.grant is None
    update = rt.store.record(
        "main", "evidence", "events", {"summary": "source corrected"}, expected=1
    )
    assert focus.card(rt.store, worker)["revised_inputs"][trace] == update
    assert "handoff" not in focus.card(rt.store, worker)
    assert "revised_inputs" in sessions.receive(second)["handoffs"][0]


@pytest.mark.parametrize(
    "bad",
    [
        {"relations": {"split_from": ["question/test@1"]}},
        {"relations": {"merged_from": ["question/tail@1"]}},
        {"relations": {"merged_from": ["question/tail@1", "question/tail@2"]}},
        {"relations": {"related_to": "question/tail@1"}},
        {"relations": {"split_from": ["evidence/events@1"]}},
        {"relations": {"split_from": ["question/tail"]}},
        {"relations": {"split_from": ["question/unknown@1"]}},
        {"relations": {"unsupported": ["question/tail@1"]}},
        {"problem": {"hypotheses": {"a": {"evidence": ["prediction/forecast@1"]}}}},
        {"problem": {"counterevidence": ["evidence/missing@1"]}},
        {"problem": {"hypotheses": {"x": "plain"}}},
        {"problem": {"levels": "kernel"}},
    ],
)
def test_invalid_links_never_partially_change_the_graph(rt, bad):
    example(rt)
    error = Research(rt).execute("question", id="test", data=bad)
    assert error.startswith("ERROR"), error
    assert not rt.store.history("question/test")


def test_other_research_line_can_link_but_not_overwrite(study, monkeypatch, tmp_path):
    rt = study.rt
    trace, q = example(rt)
    child = sessions.launch(
        study,
        monkeypatch,
        tmp_path,
        goal="independent",
        investigation="independent",
        sources=[trace],
    )
    other = question(rt, "unrelated", question="hidden task")
    assert "ERROR" in Research(child).execute("questions", ref=other)
    assert "ERROR" in Research(child).execute("evolve", ref=q, data={"status": "closed"})
    linked = question(child, "alternative", relations={"related_to": [q]})
    assert view(rt, linked)["data"]["investigation"] == "independent"
    assert view(rt, q)["current"] == q
    assert not child.store.history("workflow/research")


def test_cross_topic_worker_sees_correction_but_not_unrelated_payload(study, tmp_path, monkeypatch):
    trace, q = example(study.rt)
    child = sessions.launch(
        study,
        monkeypatch,
        tmp_path,
        goal="audit independently",
        investigation="independent",
        sources=[q],
    )
    assert sessions.receive(child)["records"][q]["problem"]["gap"] == "late producer"
    corrected = study.rt.store.record(
        "main", "evidence", "events", {"summary": "from another mailbox"}, expected=1
    )
    alert = sessions.receive(child)
    assert alert["question_corrections"] == {q: {trace: corrected}}
    assert "from another mailbox" not in str(alert)
    assert not sessions.receive(child)
    child.recover = True
    restored = sessions.receive(child)
    assert "late producer" not in str(restored)
    assert restored["records"][q]["changed_sources"] == {trace: corrected}
    assert view(child, q)["changed_sources"] == {trace: corrected}


def test_evolution_updates_compact_context_and_keeps_real_source_changes(rt):
    trace, q = example(rt)
    newer = revise(rt, q, problem={"hypotheses": {"shape": {"test": "huge attachment " * 300}}})
    trial = call(
        rt, "candidate", id="check", data={"title": "scan", "changes": "tiling"}, sources=[newer]
    )
    linked = trial["linked_questions"]
    assert linked["revised_inputs"] == {}
    assert linked["questions"][newer]["problem"]["hypothesis_count"] == 2
    assert "huge attachment" not in str(linked)
    assert "huge attachment" not in str(rt.summary(compact=True)["research_context"])
    evidence = rt.store.record("main", "evidence", "replacement", {"summary": "new reading"})
    answer = revise(rt, newer, problem={"hypotheses": {"shape": {"evidence": [evidence]}}})
    assert trace not in view(rt, answer)["sources"]
    assert view(rt, newer)["changed_sources"] == {}
    assert view(rt, answer)["data"]["problem"]["hypotheses"]["shape"]["test"].startswith(
        "huge attachment"
    )
