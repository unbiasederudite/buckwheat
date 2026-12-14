"""The responded model id, checked against the real LiteLLM talking to a local fake provider."""

from collections.abc import Callable
from typing import Any

import pytest

import sample_graphs
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from e2e_support import Scripted
from fakes import AgentSession, by_model, make_session, run_completion, tokens
from scripted_provider import OMITTED, Reply, ScriptedProvider, text_reply

USER = Message(role="user", parts=[TextPart(text="hi")])


@pytest.fixture(autouse=True)
def api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "AZURE_AI_API_KEY",
        "FIREWORKS_AI_API_KEY",
        "HOSTED_VLLM_API_KEY",
    ):
        monkeypatch.setenv(variable, "not-a-real-key")


def named_reply(model: Any = OMITTED) -> Reply:
    return text_reply("hello", prompt_tokens=5, completion_tokens=2, model=model)


async def responded_model_id(
    scripted: Scripted, method: str, requested_litellm_id: str, replied_model: Any
) -> str:
    provider = scripted(named_reply(replied_model))
    model = Model(
        litellm_id=requested_litellm_id,
        litellm_params={"api_base": provider.url, "num_retries": 0, "timeout": 10},
    )
    completion_runner = CompletionRunner()
    request = CompletionRequest(model, "Be brief.", [USER])
    await run_completion(completion_runner, request, method)
    [responded_model_id] = by_model(completion_runner)
    return responded_model_id


@pytest.mark.parametrize(
    ("requested_litellm_id", "replied_model", "expected"),
    [
        ("openai/gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        ("openrouter/openai/gpt-4o", "openai/gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        ("openrouter/anthropic/claude-3.5-haiku", "anthropic/claude-3.5-haiku", "claude-3.5-haiku"),
        ("azure_ai/model_router/x", "gpt-4o", "gpt-4o"),
        ("azure_ai/model_router/x", "azure_ai/gpt-4o", "gpt-4o"),
        ("fireworks_ai/accounts/fireworks/models/llama", "llama-x", "llama-x"),
    ],
    ids=[
        "openai_dated_name",
        "openrouter_drops_the_inner_provider",
        "openrouter_other_vendor",
        "azure_router_prefixes_itself",
        "azure_router_doubles_the_prefix",
        "fireworks_prefixes_itself",
    ],
)
async def test_the_answered_id_is_the_model_name_without_any_provider_prefix(
    scripted: Scripted,
    method: str,
    requested_litellm_id: str,
    replied_model: str,
    expected: str,
) -> None:
    assert (
        await responded_model_id(scripted, method, requested_litellm_id, replied_model) == expected
    )


@pytest.mark.parametrize("replied_model", [OMITTED, None, ""], ids=["omitted", "null", "empty"])
@pytest.mark.parametrize(
    ("requested_litellm_id", "expected"),
    [
        ("openai/gpt-4o", "gpt-4o"),
        ("openrouter/openai/gpt-4o", "gpt-4o"),
    ],
)
async def test_a_provider_that_names_no_model_leaves_the_name_of_the_requested_one(
    scripted: Scripted,
    method: str,
    requested_litellm_id: str,
    expected: str,
    replied_model: Any,
) -> None:
    assert (
        await responded_model_id(scripted, method, requested_litellm_id, replied_model) == expected
    )


async def real_litellm_session(
    provider: ScriptedProvider, entrypoint: Callable[..., Any]
) -> AgentSession:
    params = {"api_base": provider.url, "num_retries": 0, "timeout": 10}
    model = Model(litellm_id="openai/gpt-4o", litellm_params=params)
    agent = LangGraphAgent(
        name="helper", instructions="Be brief.", model=model, entrypoint=entrypoint
    )
    return await make_session(agent)


async def test_a_turn_records_the_model_that_answered(
    scripted: Scripted,
) -> None:
    provider = scripted(named_reply("gpt-4o-2024-08-06"))
    session = await real_litellm_session(provider, sample_graphs.build_single)

    turn = await session.run_turn("hi")

    assert list(by_model(turn)) == ["gpt-4o-2024-08-06"]
    assert tokens(turn.spend) == (5, 2)


async def test_a_turn_whose_calls_are_answered_by_different_models_keeps_each_apart(
    scripted: Scripted,
) -> None:
    provider = scripted(named_reply("gpt-4o-mini-2024-07-18"), named_reply("gpt-4o-2024-08-06"))
    session = await real_litellm_session(provider, sample_graphs.build_two_steps)

    turn = await session.run_turn("hi")

    assert list(by_model(turn)) == ["gpt-4o-mini-2024-07-18", "gpt-4o-2024-08-06"]
    assert all(tokens(spend) == (5, 2) for spend in by_model(turn).values())
    costs = [spend.cost_usd for spend in by_model(turn).values()]
    assert turn.spend.cost_usd == pytest.approx(sum(cost or 0 for cost in costs))
