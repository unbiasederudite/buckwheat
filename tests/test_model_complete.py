import contextlib

import litellm
import pytest
from litellm.types.utils import PromptTokensDetailsWrapper
from litellm.types.utils import Usage as LiteLLMUsage

from agent.exceptions import AgentFailedError
from agent.libraries import apply_library_settings
from agent.messages import Message, TextPart
from agent.model import Completion, Model
from agent.usage import Usage
from fakes import fake_litellm, litellm_reply


def user_message(text: str) -> Message:
    return Message(role="user", parts=[TextPart(text=text)])


@pytest.fixture(params=["complete", "acomplete"])
def method(request: pytest.FixtureRequest) -> str:
    """The Model method under test: the sync one or the async one."""
    return str(request.param)


async def complete(model: Model, method: str, history: list[Message]) -> Completion:
    if method == "complete":
        return model.complete("Be brief.", history)
    return await model.acomplete("Be brief.", history)


async def test_the_reply_and_usage_come_from_the_litellm_completion(method: str) -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "Hello there"})

    completion = await complete(model, method, [user_message("hi")])

    assert completion == Completion(
        message=Message(role="assistant", parts=[TextPart(text="Hello there")]),
        usage=Usage(input_tokens=10, output_tokens=20),
    )


async def test_request_carries_instructions_then_history_and_the_models_litellm_params(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"temperature": 0.2})
    history = [
        user_message("hi"),
        Message(role="assistant", parts=[TextPart(text="hello"), TextPart(text=" there")]),
        user_message("again"),
    ]

    completion = await complete(model, method, history)

    assert calls == [
        {
            "model": "openai/gpt-4o",
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello there"},
                {"role": "user", "content": "again"},
            ],
        }
    ]
    assert completion.usage == Usage(input_tokens=7, output_tokens=3)


async def test_a_failing_call_does_not_print_litellms_help_banner_when_configured_off(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    apply_library_settings({"litellm": {"suppress_debug_info": True}})
    unreachable_model = Model(
        litellm_model_id="openai/gpt-4o",
        litellm_params={
            "api_base": "http://127.0.0.1:9",
            "api_key": "x",
            "num_retries": 0,
            "timeout": 3,
        },
    )

    with contextlib.suppress(Exception):
        await complete(unreachable_model, method, [user_message("hi")])

    captured = capsys.readouterr()
    assert "Give Feedback" not in captured.out + captured.err


@pytest.mark.parametrize(
    ("details", "cache_read", "cache_write"),
    [
        (PromptTokensDetailsWrapper(cached_tokens=40), 40, 0),
        (PromptTokensDetailsWrapper(), 0, 0),
        (PromptTokensDetailsWrapper(cached_tokens=10, cache_creation_tokens=30), 10, 30),
        (None, 0, 0),
    ],
    ids=["cache_read", "no_counts", "cache_read_and_write", "no_details"],
)
async def test_cache_input_tokens_come_from_the_prompt_token_details(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    details: PromptTokensDetailsWrapper | None,
    cache_read: int,
    cache_write: int,
) -> None:
    usage = LiteLLMUsage(
        prompt_tokens=100, completion_tokens=20, total_tokens=120, prompt_tokens_details=details
    )
    fake_litellm(monkeypatch, litellm_reply(usage=usage))
    model = Model(litellm_model_id="openai/gpt-4o")

    completion = await complete(model, method, [user_message("hi")])

    assert completion.usage == Usage(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=cache_read,
        cache_write_input_tokens=cache_write,
    )


async def test_a_reply_without_text_fails_but_keeps_the_tokens_it_cost(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_reply(None))
    model = Model(litellm_model_id="openai/gpt-4o")

    with pytest.raises(AgentFailedError, match="Cannot read reply: no text") as raised:
        await complete(model, method, [user_message("hi")])

    assert raised.value.usage == Usage(input_tokens=7, output_tokens=3)
