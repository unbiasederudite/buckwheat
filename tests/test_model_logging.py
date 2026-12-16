"""The events of a model call: what it cost and how long it took, never what was said."""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from buckwheat.exceptions import ModelFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from fakes import (
    cause_name,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    only,
    run_completion,
    within,
)

pytestmark = pytest.mark.usefixtures("record_debug_logs")

MODEL = Model(litellm_id="openai/gpt-4o")
MESSAGES = [Message(role="user", parts=[TextPart(text="a private question")])]


async def call(method: str, completion_runner: CompletionRunner | None = None) -> Message:
    runner = CompletionRunner() if completion_runner is None else completion_runner
    request = CompletionRequest(MODEL, "Be brief and private.", MESSAGES)
    return (await run_completion(runner, request, method)).message


async def test_a_call_is_logged_with_its_models_tokens_cost_and_finish_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    usage = SimpleNamespace(
        prompt_tokens=7,
        completion_tokens=5,
        prompt_tokens_details=None,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
    )
    reply = litellm_response(
        "a private answer",
        usage=usage,
        responded_model="openai/gpt-4o-2024-08-06",
        response_cost=0.002,
    )
    fake_litellm(monkeypatch, reply)

    await call(method)

    found = only(caplog)
    assert (found.getMessage(), found.levelno, found.name) == (
        "model_call_finished",
        logging.DEBUG,
        "buckwheat.model.completion_runner",
    )
    assert found.status == "completed"  # type: ignore[attr-defined]
    assert found.requested_litellm_id == "openai/gpt-4o"  # type: ignore[attr-defined]
    assert found.responded_model_id == "gpt-4o-2024-08-06"  # type: ignore[attr-defined]
    assert (found.input_tokens, found.output_tokens) == (7, 3)  # type: ignore[attr-defined]
    assert found.reasoning_tokens == 2  # type: ignore[attr-defined]
    assert found.cost_usd == 0.002  # type: ignore[attr-defined]
    assert found.finish_reason == "stop"  # type: ignore[attr-defined]
    assert isinstance(found.duration_ms, int)  # type: ignore[attr-defined]


async def test_a_response_that_names_no_model_is_logged_with_the_requested_model_without_provider(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("ok"))

    await call(method)

    found = only(caplog)
    assert found.requested_litellm_id == "openai/gpt-4o"  # type: ignore[attr-defined]
    assert found.responded_model_id == "gpt-4o"  # type: ignore[attr-defined]


async def test_a_cost_that_is_unknown_is_logged_as_none(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("answer", response_cost=None))

    await call(method)

    assert only(caplog).cost_usd is None  # type: ignore[attr-defined]


async def test_neither_the_instructions_nor_the_text_of_a_call_are_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("a private answer"))

    await call(method)

    assert caplog.records
    text = repr([record.__dict__ for record in caplog.records])
    assert "private" not in text


async def test_a_provider_error_is_logged_as_a_warning_with_its_type_and_its_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    class ProviderDown(Exception):
        pass

    def fail(**kwargs: Any) -> None:
        raise ProviderDown("the key sk-private was rejected")

    async def afail(**kwargs: Any) -> None:
        fail(**kwargs)

    monkeypatch.setattr(litellm, "completion", fail)
    monkeypatch.setattr(litellm, "acompletion", afail)

    with pytest.raises(ProviderDown):
        await call(method)

    found = only(caplog)
    assert (found.getMessage(), found.levelno) == ("model_call_finished", logging.WARNING)
    assert found.status == "failed"  # type: ignore[attr-defined]
    assert cause_name(found) == "ProviderDown"
    assert found.requested_litellm_id == "openai/gpt-4o"  # type: ignore[attr-defined]
    assert found.exc_info is not None  # a script may catch the error: it is logged here too
    written = logging.Formatter().formatException(found.exc_info)
    assert written.startswith("Traceback (most recent call last)")
    assert written.endswith("ProviderDown: the key sk-private was rejected")


async def test_a_call_the_limit_refuses_is_not_logged_because_none_was_made(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("answer"))
    completion_runner = CompletionRunner().with_model_call_budget(1)
    await call(method, completion_runner)
    caplog.clear()

    with pytest.raises(ModelFailedError, match="calls made"):
        await call(method, completion_runner)

    assert caplog.records == []


async def test_a_reply_that_cannot_be_used_is_logged_as_a_failed_call_with_what_it_cost(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    reply = litellm_response(
        "half an answ",
        prompt_tokens=7,
        completion_tokens=3,
        responded_model="openai/gpt-4o-2024-08-06",
        response_cost=0.002,
        finish_reason="length",
    )
    fake_litellm(monkeypatch, reply)

    with pytest.raises(ModelFailedError, match="cut off"):
        await call(method)

    found = only(caplog)
    assert (found.getMessage(), cause_name(found)) == ("model_call_finished", "ModelFailedError")
    assert found.status == "failed"  # type: ignore[attr-defined]
    assert found.responded_model_id == "gpt-4o-2024-08-06"  # type: ignore[attr-defined]
    assert (found.input_tokens, found.output_tokens) == (7, 3)  # type: ignore[attr-defined]
    assert found.cost_usd == 0.002  # type: ignore[attr-defined]
    assert found.finish_reason == "length"  # type: ignore[attr-defined]


async def test_a_reply_whose_usage_cannot_be_read_is_logged_without_tokens(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    fake_litellm(monkeypatch, SimpleNamespace(model="openai/gpt-4o"))

    with pytest.raises(ModelFailedError, match="Cannot read response"):
        await call(method)

    found = only(caplog)
    assert (found.status, cause_name(found)) == ("failed", "AttributeError")  # type: ignore[attr-defined]
    assert not any(hasattr(found, name) for name in ("input_tokens", "cost_usd", "finish_reason"))


async def test_a_cancelled_model_call_is_logged_as_cancelled_without_an_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked = asyncio.Event()

    async def never_answers(**kwargs: Any) -> None:
        asked.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(litellm, "acompletion", never_answers)
    task = asyncio.create_task(call("arun"))
    await within(asked.wait())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    found = only(caplog)
    assert (found.getMessage(), found.levelno) == ("model_call_finished", logging.DEBUG)
    assert (found.status, found.exc_info) == ("cancelled", None)  # type: ignore[attr-defined]
    assert found.requested_litellm_id == "openai/gpt-4o"  # type: ignore[attr-defined]
    assert isinstance(found.duration_ms, int)  # type: ignore[attr-defined]


async def test_a_call_logs_the_tools_the_model_asked_for_but_no_made_up_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, method: str
) -> None:
    calls = [
        litellm_tool_call("call-1", "My number is 12", "{}"),
        litellm_tool_call("call-2", "made_up", "{}"),
    ]
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=calls))

    await call(method)

    assert only(caplog).tool_call_names == ["<invalid>", "made_up"]  # type: ignore[attr-defined]
