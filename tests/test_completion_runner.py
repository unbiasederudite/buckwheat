"""A CompletionRunner: what calls a Model for one Turn and records each call in a ledger."""

import pytest

from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from buckwheat.model.litellm_request import build_litellm_request
from fakes import fake_litellm, litellm_response

HI = [Message(role="user", parts=[TextPart(text="hi")])]


@pytest.mark.parametrize("method", ["run", "arun"])
async def test_a_call_returns_its_message_with_the_call_that_was_recorded(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("one", responded_model="gpt-4o-2024-08-06"))
    runner = CompletionRunner()
    request = CompletionRequest(Model(litellm_id="openai/gpt-4o"), "Be brief.", HI)

    completion = runner.run(request) if method == "run" else await runner.arun(request)

    assert completion.message.text == "one"
    assert completion.call.message_id == completion.message.id
    assert completion.call.model_id == "gpt-4o-2024-08-06"
    assert runner.model_calls == [completion.call]


def test_a_request_is_built_into_the_arguments_of_a_litellm_call() -> None:
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"temperature": 0})

    arguments = build_litellm_request(CompletionRequest(model, "Be brief.", HI))

    assert (arguments["model"], arguments["temperature"]) == ("openai/gpt-4o", 0)
    assert arguments["messages"][0] == {"role": "system", "content": "Be brief."}


async def test_a_call_uses_the_model_and_params_of_its_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("one"))
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"temperature": 0})

    await CompletionRunner().arun(CompletionRequest(model, "Be brief.", HI))

    assert (requests[0]["model"], requests[0]["temperature"]) == ("openai/gpt-4o", 0)


async def test_calls_of_different_models_are_recorded_in_the_same_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("one"))
    completion_runner = CompletionRunner()
    completion_runner = completion_runner

    await completion_runner.arun(CompletionRequest(Model(litellm_id="openai/gpt-4o"), "Hi.", HI))
    await completion_runner.arun(
        CompletionRequest(Model(litellm_id="openai/gpt-4o-mini"), "Hi.", HI)
    )

    assert [request["model"] for request in requests] == ["openai/gpt-4o", "openai/gpt-4o-mini"]
    assert len(completion_runner.model_calls) == 2
