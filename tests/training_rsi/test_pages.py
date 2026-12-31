"""Research prompt views retain exact audit text and never import another actor's pages."""

import copy
import json
from types import SimpleNamespace

import pytest

from .test_runtime import rt as rt
from flagscale_agent.react.history import HistoryManager
from flagscale_agent.react.training import pages
from flagscale_agent.react.training.tools import Research

RAW = "甲" * 8000 + "🚀 kernel=128" + "尾" * 6000


def exchange(h):
    names = ["research", "shell", "read_file", "measure", "shell_jobs", "shell"]
    h.append(
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": str(i), "name": n, "input": {}}
                for i, n in enumerate(names)
            ],
        }
    )
    h.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": str(i),
                    "content": RAW if i != 5 else "short",
                }
                for i in range(len(names))
            ],
        }
    )


def test_own_session_range_resume_and_advisory(rt):
    h = HistoryManager()
    rt.focused = True
    exchange(h)
    blocks = h.messages[-1]["content"]
    blocks[1]["content"] += "\nGUARD"
    rt.deliver(h)
    audit = h._full_log[1]
    assert audit["content"][1]["content"] == RAW
    assert set(audit["_training_pages"]) == {"1", "2", "4"}
    assert blocks[1]["content"].endswith("尾\nGUARD")
    for i in (0, 3, 5):
        assert blocks[i] == audit["content"][i]
    ref = audit["_training_pages"]["1"]
    assert ref in h.get_messages()[1]["content"][1]["content"]
    prior = copy.deepcopy(h.messages)
    pages.present(h)
    assert h.messages == prior

    def read(**kwargs):
        return json.loads(Research(rt).execute("page", ref=ref, **kwargs))

    assert read()["text"] == RAW
    assert read(start=8000, length=5)["text"] == RAW[8000:8005]
    assert read(find="kernel")["match"] == 8002
    assert read(find="kernel", start=8003)["match"] == -1
    assert read(start=len(RAW))["text"] == ""
    for opts in (dict(start=-1), dict(length=False), dict(start=0.1), dict(find="")):
        assert Research(rt).execute("page", ref=ref, **opts).startswith("ERROR:")
    for _ in range(5):
        h.append({"role": "user", "content": "ok"})
    assert h.evict_message(2)
    assert read()["text"] == RAW
    restored = HistoryManager()
    restored._full_log = json.loads(json.dumps(h._full_log))
    rt.page_history = restored
    assert read()["text"] == RAW
    assert (
        Research(SimpleNamespace(page_history=HistoryManager()))
        .execute("page", ref=ref)
        .startswith("ERROR:")
    )
    with pytest.raises(ValueError, match="unknown page"):
        pages.read(restored, pages._ref(2, 0, RAW))
    restored._full_log[1]["content"][1]["content"] += "!"
    with pytest.raises(ValueError, match="no longer"):
        pages.read(restored, ref)


def test_openai_and_untouched_user_text():
    h = HistoryManager()
    h.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "id1", "function": {"name": "shell"}}],
        }
    )
    h.append({"role": "tool", "tool_call_id": "id1", "content": RAW})
    h.append({"role": "user", "content": RAW})
    pages.present(h)
    ref = h._full_log[1]["_training_pages"]["0"]
    assert ref in h.messages[1]["content"]
    assert h.messages[2]["content"] == RAW
    assert pages.read(h, ref)["text"] == RAW


def test_normal_session_and_already_changed_result_are_untouched(rt):
    h = HistoryManager()
    exchange(h)
    rt.deliver(h)
    assert "_training_pages" not in h._full_log[1]
    h.messages[1]["content"][1]["content"] = "redacted"
    pages.present(h)
    assert "1" not in h._full_log[1]["_training_pages"]
    assert h.messages[1]["content"][1]["content"] == "redacted"


def test_topic_projection_resends_on_correction_handoff_or_reset():
    topics = {"question/latency@1": {"next_test": "trace"}, "evidence/x@1": {"gaps": ["clock"]}}

    def packet(**extra):
        return {
            "research_context": {"topics": copy.deepcopy(topics), "revised_inputs": {}},
            **extra,
        }

    initial = packet()
    previous = pages.project_topics(initial, {})
    assert initial["research_context"]["topics"] == topics
    repeat = packet()
    assert pages.project_topics(repeat, previous) == previous
    assert repeat["research_context"]["unchanged"] == ["question/latency@1"]
    assert set(repeat["research_context"]["topics"]) == {"evidence/x@1"}
    correction = packet()
    correction["research_context"]["revised_inputs"] = {"evidence/x@1": {"current": "evidence/x@2"}}
    for fresh in (correction, packet(workflow={"new_reports": [{}]}), packet(snapshot={})):
        pages.project_topics(fresh, previous)
        assert fresh["research_context"]["topics"] == topics
    assert pages.project_topics({"snapshot": {}}, previous) == {}
    topics["question/latency@1"]["delegated_to"] = ["delegation/new@1"]
    changed = packet()
    pages.project_topics(changed, previous)
    assert changed["research_context"]["topics"] == topics
