"""Regression tests for tool result history on Anthropic-compatible gateways."""

from copy import deepcopy
from unittest.mock import MagicMock, patch

import anthropic
import pytest

from flagscale_agent.react.providers.anthropic_provider import AnthropicProvider


ERROR = "The `reasoning_content` in the thinking mode must be passed back to the API."


def bad_request(message=ERROR):
    response = MagicMock(status_code=400)
    return anthropic.BadRequestError(message, response=response, body={"message": message})


@pytest.fixture
def gateway():
    with patch("flagscale_agent.react.providers.anthropic_provider.anthropic.Anthropic"):
        return AnthropicProvider("test-model", "test-key", base_url="https://gateway.invalid")


def batch(*ids):
    return [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": i, "name": "lookup", "input": {}} for i in ids
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": i, "content": "found"} for i in ids
        ]},
    ]


def test_stream_retries_rejected_batch_without_changing_history(gateway):
    messages = batch("a", "b")
    original = deepcopy(messages)
    rejected, accepted = MagicMock(), MagicMock()
    rejected.__enter__.side_effect = bad_request()
    accepted.__enter__.return_value.get_final_message.return_value = None
    stream = gateway._client.messages.stream
    stream.side_effect = [rejected, accepted]

    assert list(gateway.chat_stream(messages, [])) == [{"type": "done"}]
    accepted.__exit__.assert_called_once()
    first, retry = [c.kwargs["messages"] for c in stream.call_args_list]
    assert len(first[-1]["content"]) == 2
    assert retry[0] == original[0]
    assert retry[-1]["content"][:-1] == original[-1]["content"]
    assert retry[-1]["content"][-1]["type"] == "text"
    assert "cache_control" in retry[-1]["content"][-1]
    assert messages == original

    # Keep the recovered boundary stable when a later tool result arrives.
    continued = gateway._build_kwargs(messages + batch("c"), [])["messages"]
    assert continued[1]["content"][-1]["type"] == "text"
    assert len(continued[-1]["content"]) == 1
    assert len(gateway._build_kwargs(batch("d"), [])["messages"][-1]["content"]) == 1


def test_repeated_rejection_stops_after_one_retry(gateway):
    create = gateway._client.messages.create
    create.side_effect = bad_request()
    with pytest.raises(anthropic.BadRequestError):
        gateway.chat(batch("a"), [])
    assert create.call_count == 2


@pytest.mark.parametrize("case", ["native", "other_error", "user_text", "mixed"])
def test_does_not_retry_unrelated_requests(gateway, case):
    if case == "native":
        gateway._is_third_party = False
    messages = batch("a")
    if case == "user_text":
        messages.append({"role": "user", "content": "hello"})
    if case == "mixed":
        messages[-1]["content"].append({"type": "text", "text": "hello"})
    create = gateway._client.messages.create
    create.side_effect = bad_request("invalid model" if case == "other_error" else ERROR)
    with pytest.raises(anthropic.BadRequestError):
        gateway.chat(messages, [])
    assert create.call_count == 1


def test_no_replay_after_stream_has_started(gateway):
    def events():
        yield MagicMock(type="content_block_start", content_block=MagicMock(type="tool_use", id="a"))
        raise bad_request()

    stream = gateway._client.messages.stream
    stream.return_value.__enter__.return_value = events()
    response = gateway.chat_stream(batch("a"), [])
    assert next(response)["type"] == "tool_start"
    with pytest.raises(anthropic.BadRequestError):
        next(response)
    assert stream.call_count == 1
    stream.return_value.__exit__.assert_called_once()
