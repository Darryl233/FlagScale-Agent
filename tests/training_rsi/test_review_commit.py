"""The coordinator's research edit and its review answer commit together."""

import pytest

from .test_research_guard import call, deliver, measure, observer as observer
from .test_runtime import rt as rt
from flagscale_agent.react.training.tools import Research


@pytest.fixture
def edit(rt, observer):
    call(rt, "question", id="setup", data={"question": "Which observation?"})
    source = measure(rt, "base")
    review = deliver(rt)["decision_event"]["review"]["ref"]
    return dict(
        id="setup",
        expected=1,
        write_id="revise-setup",
        data={"judgment": "Limited coverage"},
        sources=[source],
        review_ref=review,
        review_response="Keep the scope narrow.",
    )


@pytest.mark.parametrize("bad", [{"sources": ["evidence/absent@1"]}, {"expected": 0}])
def test_failed_question_keeps_review_open_and_permits_corrected_retry(rt, edit, bad):
    result = Research(rt).execute("question", **{**edit, **bad})
    assert result.startswith("ERROR"), result
    assert rt.store.current("question/setup") == "question/setup@1"
    review = edit["review_ref"]
    assert rt.store.current(review.partition("@")[0]) == review
    restored = rt.research_guard.on_delivery([], restoring=True)
    assert restored["unanswered_reviews"] == [review]
    measure(rt, "unrelated")
    assert "post_review_measurement" not in deliver(rt).get("decision_event", {}).get("events", [])

    corrected = dict(edit, review_response="Collect another observation.")
    assert call(rt, "question", **corrected)["ref"] == "question/setup@2"
    assert rt.store.history(review)[-1]["data"]["response"] == corrected["review_response"]


def test_question_retry_preserves_authors_sources_and_later_answers(rt, edit):
    ref = call(rt, "question", **edit)["ref"]
    assert ref == "question/setup@2"
    assert call(rt, "question", **edit)["ref"] == ref
    question = rt.store.lookup(ref)
    assert question["author"] == "main" and question["links"] == {"input": edit["sources"]}
    assert question["data"]["question"] == "Which observation?"
    assert edit["review_response"] not in str(question)
    before, answer = rt.store.history(edit["review_ref"])
    assert "response" not in before["data"]
    assert answer["data"]["response"] == edit["review_response"]
    assert rt.store.lookup(answer["ref"])["author"] == "runtime"

    later = rt.research_guard.respond(answer["ref"], "Further observations arrived.")
    assert call(rt, "question", **edit)["ref"] == ref
    assert rt.store.current("question/setup") == ref
    assert rt.store.current(later.partition("@")[0]) == later


def test_same_write_id_cannot_change_answer_even_with_current_review_version(rt, edit):
    call(rt, "question", **edit)
    versions = rt.store.history(edit["review_ref"])
    changed = dict(edit, review_ref=versions[-1]["ref"], review_response="A different answer.")
    result = Research(rt).execute("question", **changed)
    assert result.startswith("ERROR"), result
    assert rt.store.history(edit["review_ref"]) == versions
    assert rt.store.current("question/setup") == "question/setup@2"


def test_stale_reply_does_not_commit_a_valid_question(rt, edit):
    rt.research_guard.respond(edit["review_ref"], "An earlier answer.")
    versions = rt.store.history(edit["review_ref"])
    result = Research(rt).execute("question", **edit)
    assert result.startswith("ERROR"), result
    assert rt.store.history(edit["review_ref"]) == versions
    assert rt.store.current("question/setup") == "question/setup@1"


def test_failed_answer_insert_rolls_back_question_and_delivery(rt, edit):
    # Merely reversing the order of two independent writes cannot pass this case.
    with rt.store.connection(write=True) as db:
        db.execute(
            """CREATE TRIGGER fail_answer BEFORE INSERT ON records
            WHEN NEW.kind='decision_review' AND NEW.version=2
            BEGIN SELECT RAISE(ABORT, 'injected answer failure'); END"""
        )
    result = Research(rt).execute("question", **edit)
    assert result.startswith("ERROR") and "injected answer failure" in result
    assert len(rt.store.history(edit["review_ref"])) == 1
    assert rt.store.current("question/setup") == "question/setup@1"
    with rt.store.connection() as db:
        assert not db.execute("SELECT 1 FROM tr_mail WHERE ref='question/setup@2'").fetchone()
        assert not db.execute(
            "SELECT 1 FROM writes WHERE write_id=?", (edit["write_id"],)
        ).fetchone()


def test_new_declaration_challenge_does_not_consume_previous_answer(rt, edit):
    held = call(
        rt,
        "record",
        kind="baseline",
        id="b",
        data={"summary": "Provisional"},
        review_ref=edit["review_ref"],
        review_response=edit["review_response"],
    )
    assert held["committed"] is False and held["review_ref"] != edit["review_ref"]
    assert not rt.store.history("baseline/b")
    assert len(rt.store.history(edit["review_ref"])) == 1


def test_failed_finish_keeps_review_open_until_success(rt, observer):
    rt.store.record("main", "evidence", "sample", {"summary": "Partial coverage"})
    held = call(rt, "finish", outcome="complete", summary="Limited conclusion")
    review = held["review_ref"]
    args = dict(outcome="complete", review_ref=review, review_response="Limit the scope.")
    result = Research(rt).execute(
        "finish", summary="A gain of 100 ms\n预算 40 GiB，预估 2.9 ms", **args
    )
    assert result.startswith("ERROR") and rt.finish is None
    assert "[10:16] '100 ms'" in result and "'40 GiB'" in result and "'2.9 ms'" in result
    assert len(rt.store.history(review)) == 1
    assert call(rt, "finish", summary="Limited conclusion", **args)["outcome"] == "complete"
    assert rt.store.history(review)[-1]["data"]["response"] == args["review_response"]
    observer.assert_called_once()
