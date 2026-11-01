import contextlib
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from litellm.exceptions import AuthenticationError
from litellm.types.utils import PromptTokensDetailsWrapper
from litellm.types.utils import Usage as LiteLLMUsage

from agent.agent import Agent
from agent.engine import Engine
from agent.exceptions import TurnFailedError
from agent.frameworks.completion import CompletionFramework
from agent.libraries import apply_library_settings
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.model import Model
from agent.usage import Usage

AGENT = Agent(
    instructions="Be brief.",
    framework_name="completion",
    allowed_model_names=["small"],
    default_model_name="small",
)


def user_message(text: str) -> Message:
    return Message(role="user", parts=[TextPart(text=text)])


async def test_response_messages_and_usage_come_from_the_litellm_completion() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "Hello there"})

    result = await CompletionFramework().run(AGENT, model, [user_message("hi")])

    assert result.response_messages == [
        Message(role="assistant", parts=[TextPart(text="Hello there")])
    ]
    assert result.usage == Usage(input_tokens=10, output_tokens=20)


async def test_request_carries_instructions_then_history_and_the_models_litellm_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        message = SimpleNamespace(content="ok")
        usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3, prompt_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"temperature": 0.2})
    history = [
        user_message("hi"),
        Message(role="assistant", parts=[TextPart(text="hello"), TextPart(text=" there")]),
        user_message("again"),
    ]

    result = await CompletionFramework().run(AGENT, model, history)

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
    assert result.usage == Usage(input_tokens=7, output_tokens=3)


async def test_provider_error_fails_the_turn_and_leaves_history_unchanged() -> None:
    refusal = AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o")
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": refusal})
    engine = Engine(
        {"completion": CompletionFramework()}, {"helper": AGENT}, {"small": model}, InMemoryMemory()
    )
    session_id = await engine.create_session()

    with pytest.raises(TurnFailedError, match=r"AuthenticationError.*bad key"):
        await engine.send_turn(session_id, "hi", agent_name="helper")

    assert await engine.history(session_id) == []


async def test_a_failing_call_does_not_print_litellms_help_banner_when_configured_off(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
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
        await CompletionFramework().run(AGENT, unreachable_model, [user_message("hi")])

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
    details: PromptTokensDetailsWrapper | None,
    cache_read: int,
    cache_write: int,
) -> None:
    async def fake_acompletion(**_: Any) -> SimpleNamespace:
        message = SimpleNamespace(content="ok")
        usage = LiteLLMUsage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details=details,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    model = Model(litellm_model_id="openai/gpt-4o")

    result = await CompletionFramework().run(AGENT, model, [user_message("hi")])

    assert result.usage == Usage(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=cache_read,
        cache_write_input_tokens=cache_write,
    )
