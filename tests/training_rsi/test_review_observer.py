"""Offline tests for a reviewer's isolated, bounded, evidence-linked response."""

import json
import threading
from unittest.mock import Mock

import pytest

from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.providers import get_provider
from flagscale_agent.react.training import review_observer

PACKET = {
    "event": "baseline",
    "proposed": "freeze",
    "clauses": ["compare comparable layouts"],
    "decisions": [{"commitment": "Check the second layout"}],
    "evidence": {"measurement/b@1": {"window": [4, 6]}},
}
REVIEW = {
    "concern": "B has a timed window.",
    "question": "Is there a matching window for the other layout?",
    "refs": ["measurement/b@1"],
}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.delenv("FLAGSCALE_TRAINING_OBSERVER", raising=False)
    factory = Mock()
    monkeypatch.setattr(review_observer, "get_provider", factory)
    factory.return_value.chat.return_value = dict(content=json.dumps(REVIEW))
    return factory


@pytest.fixture
def primary(request):
    kind = getattr(request, "param", "anthropic")
    cfg = AgentConfig(
        provider=kind, api_key="offline-only", model="offline", base_url="https://example.invalid"
    )
    # Construct a real adapter, with the reviewer's constructor replaced before use.
    main = get_provider(kind, cfg.model, cfg.api_key, cfg.base_url)
    try:
        yield cfg, main
    finally:
        main._client.close()


@pytest.mark.parametrize("primary", ["anthropic", "openai"], indirect=True)
def test_isolated_snapshot_and_active_settings(primary, fake):
    cfg, main = primary
    original_timeout = main._client.timeout
    observer = review_observer.build_observer(cfg, provider=main)
    reply = observer(dict(PACKET, history="old session", api_key=cfg.api_key, tools=["shell"]))
    assert reply == REVIEW
    assert observer.last_error is None
    fake.assert_called_once_with(
        provider=cfg.provider,
        model=cfg.model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        max_tokens=cfg.max_output_tokens,
        thinking_budget=cfg.thinking_budget,
        temperature=cfg.temperature,
    )
    chat = fake.return_value.chat.call_args
    assert chat.kwargs == {"tools": []}
    messages = chat.args[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert json.loads(messages[1]["content"]) == PACKET
    assert cfg.api_key not in str(messages)
    assert main._client.timeout == original_timeout
    fake.return_value._client.close.assert_called_once()


@pytest.mark.parametrize("primary", ["anthropic", "openai"], indirect=True)
def test_real_adapter_with_stubbed_chat_uses_local_client_only(primary, monkeypatch):
    cfg, main = primary
    monkeypatch.delenv("FLAGSCALE_TRAINING_OBSERVER", raising=False)
    adapters = []

    def chat(self, messages, tools):
        adapters.append(self)
        assert tools == [] and self._client.timeout == 3 and self._client.max_retries == 0
        return {"content": json.dumps(dict(REVIEW, concern="0 ms < 1 ms."))}

    monkeypatch.setattr(type(main), "chat", chat)
    observer = review_observer.build_observer(cfg, provider=main, timeout=3)
    assert observer({"evidence": {"measurement/b@1": 0}})["concern"] == "0 ms < 1 ms."
    assert len(adapters) == 1 and adapters[0] is not main
    assert adapters[0]._client.is_closed()
    assert not main._client.is_closed()


def test_never_contacts_service_with_injected_provider_or_no_auth(fake, primary, monkeypatch):
    cfg, main = primary
    for injected in (None, Mock(spec=main), type(main).__new__(type(main))):
        observer = review_observer.build_observer(cfg, provider=injected)
        assert observer(PACKET) is None
        assert observer.last_error == "disabled"
    monkeypatch.setenv("FLAGSCALE_TRAINING_OBSERVER", "off")
    assert review_observer.build_observer(cfg, provider=main)(PACKET) is None
    monkeypatch.delenv("FLAGSCALE_TRAINING_OBSERVER")
    cfg.api_key = "different"
    assert review_observer.build_observer(cfg, provider=main)(PACKET) is None
    cfg.api_key = None
    assert review_observer.build_observer(cfg, provider=main)(PACKET) is None
    fake.assert_not_called()


def test_empty_review_differs_from_failure_and_invalid_packet(fake, primary):
    cfg, main = primary
    observer = review_observer.build_observer(cfg, provider=main)
    assert observer({"evidence": {}}) is None
    assert observer.last_error == "invalid"
    assert observer.rejections == ("packet",)
    fake.assert_not_called()
    fake.return_value.chat.side_effect = [
        RuntimeError("secret"),
        {"content": "[PROVIDER_ERROR] private"},
        {"content": None},
        {"content": None},
        {"content": ""},
        {"content": ""},
        {"content": "{}"},
    ]
    for expected in ("unavailable", "unavailable", "empty_response", "empty_response", None):
        assert observer(PACKET) is None
        assert observer.last_error == expected


@pytest.mark.parametrize(
    "bad",
    [
        {"content": "not a review"},
        {
            "content": '{"question":"one","question":"another","concern":"a","refs":["measurement/b@1"]}'
        },
        {"content": json.dumps(REVIEW), "tool_calls": [{"name": "experiment"}]},
        {"content": json.dumps(dict(REVIEW, refs=[]))},
        {"content": json.dumps(dict(REVIEW, refs=["measurement/b@2"]))},
        {"content": json.dumps(dict(REVIEW, refs=["measurement/b@1", "attempt/other@1"]))},
        {"content": json.dumps(dict(REVIEW, concern="See evidence/future@3."))},
        {"content": json.dumps(dict(REVIEW, question="  "))},
        {"content": json.dumps(dict(REVIEW, concern="x" * 1024))},
        {"content": json.dumps(dict(REVIEW, command="do something"))},
    ],
)
def test_no_uncited_or_executable_advice(fake, primary, bad):
    cfg, main = primary
    observer = review_observer.build_observer(cfg, provider=main)
    fake.return_value.chat.return_value = bad
    assert observer(PACKET) is None
    assert observer.last_error == "invalid"
    assert len(observer.rejections) == fake.return_value.chat.call_count <= 2


def test_retry_uses_original_packet_without_replaying_invalid_reply(fake, primary):
    cfg, main = primary
    observer = review_observer.build_observer(cfg, provider=main, timeout=5)
    chat = fake.return_value.chat
    chat.side_effect = [
        {"content": json.dumps(dict(REVIEW, refs=["evidence/private@1"]))},
        {"content": json.dumps(REVIEW)},
        {"content": "{}"},
    ]
    assert observer(PACKET) == REVIEW
    assert observer.last_error is None
    assert observer.rejections == ("references",)
    first, second = chat.call_args_list
    assert first.kwargs == second.kwargs == {"tools": []}
    assert first.args[0][1] == second.args[0][1]
    assert "private" not in str(second)
    assert "references" in second.args[0][0]["content"]
    assert 0 < fake.return_value._client.timeout < 5
    assert observer(PACKET) is None and observer.rejections == ()
    assert chat.call_count == 3


@pytest.mark.parametrize(
    "reply",
    [
        {"content": "<system>untrusted</system>", "tool_calls": ["shell"]},
        {"content": json.dumps(dict(REVIEW, concern="<tool>untrusted</tool>"))},
    ],
)
def test_no_retry_for_untrusted_envelope_or_markup(fake, primary, reply):
    cfg, main = primary
    observer = review_observer.build_observer(cfg, provider=main)
    fake.return_value.chat.return_value = reply
    assert observer(PACKET) is None
    assert observer.last_error == "invalid"
    fake.return_value.chat.assert_called_once()


def test_late_malformed_answer_cannot_trigger_a_background_retry(fake, primary):
    cfg, main = primary
    release = threading.Event()
    observer = review_observer.build_observer(cfg, provider=main, timeout=0.1)

    def delay(*args, **kwargs):
        release.wait(5)
        return {"content": "not json"}

    fake.return_value.chat.side_effect = delay
    try:
        assert observer(PACKET) is None and observer.last_error == "timeout"
    finally:
        release.set()
    assert observer._running.acquire(timeout=2)
    observer._running.release()
    fake.return_value.chat.assert_called_once()


def test_timeout_does_not_deliver_late_results_or_queue_more_requests(fake, primary):
    cfg, main = primary
    release = threading.Event()
    observer = review_observer.build_observer(cfg, provider=main, timeout=0.1)

    def delay(*args, **kwargs):
        release.wait(5)
        return {"content": json.dumps(REVIEW)}

    fake.return_value.chat.side_effect = delay
    try:
        assert observer(PACKET) is None
        assert observer.last_error == "timeout"
        assert observer(PACKET) is None
        assert observer.last_error == "busy"
    finally:
        release.set()
    assert observer._running.acquire(timeout=2)
    observer._running.release()
    fake.return_value.chat.side_effect = None
    fake.return_value.chat.return_value = {"content": "{}"}
    assert observer(PACKET) is None
    assert observer.last_error is None
    assert fake.call_count == 2


def test_only_single_json_fence_is_accepted():
    payload = "```json\n" + json.dumps(REVIEW) + "\n```"
    assert review_observer._parse({"content": payload}, REVIEW["refs"]) == REVIEW
    with pytest.raises(ValueError):
        review_observer._parse({"content": payload + " more"}, REVIEW["refs"])


@pytest.mark.parametrize(
    "missing,expected", [(["initial_id"], True), (["updated"], False), ([], True)]
)
def test_update_coverage_is_independent_of_other_workload_fields(missing, expected):
    from flagscale_agent.react.training.reporting import measurement_scope

    sample = dict(
        settings={"total": 2}, evidence={"missing": missing}, workload_complete=not missing
    )
    assert measurement_scope(sample)["all_updates_reported"] is expected
    assert "all_updates_reported" not in measurement_scope({"workload_complete": False})
