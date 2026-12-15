"""A LangChainAgent runs LangChain's agent loop with the Model and the Tools of the Turn."""

from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    TodoListMiddleware,
    wrap_model_call,
)
from pydantic import ValidationError

import tool_samples
from buckwheat.agents.langchain import LangChainAgent
from buckwheat.exceptions import AgentFailedError, ModelFailedError
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRunner, Model
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool
from error_support import raises_because
from fakes import (
    SMALL,
    by_model,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    tokens_by_model,
    without_ids,
)

MODEL = Model(litellm_id="openai/gpt-4o")
USER = Message(role="user", parts=[TextPart(text="add 2 and 3")])


def make_agent(**fields: object) -> LangChainAgent:
    return LangChainAgent(instructions="Be brief.", name="helper", model=SMALL, **fields)  # type: ignore[arg-type]


def tools() -> dict[str, Tool]:
    return {"add": PythonTool(function=tool_samples.add)}


def asks_for_add() -> object:
    return litellm_response(None, tool_calls=[litellm_tool_call("c1", "add", '{"a": 2, "b": 3}')])


async def test_the_agent_answers_and_the_call_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    completion_runner = CompletionRunner()
    requests = fake_litellm(monkeypatch, litellm_response("Hello there"))

    response_messages = await make_agent().run(completion_runner, MODEL, [USER])

    assert without_ids(response_messages) == without_ids(
        [Message(role="assistant", parts=[TextPart(text="Hello there")])]
    )
    assert requests[0]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


async def test_the_agent_runs_the_tool_the_model_asks_for(monkeypatch: pytest.MonkeyPatch) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))  # type: ignore[arg-type]

    response_messages = await make_agent().run(completion_runner, MODEL, [USER], tools())

    assert without_ids(response_messages) == without_ids(
        [
            Message(
                role="assistant",
                parts=[
                    ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 2, "b": 3})
                ],
            ),
            Message(role="tool", parts=[ToolResultPart(tool_call_id="c1", text="5")]),
            Message(role="assistant", parts=[TextPart(text="The sum is 5.")]),
        ]
    )
    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (14, 6)}


async def test_the_ids_of_the_reply_match_the_ones_in_the_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("Hello there"))

    response_messages = await make_agent().run(completion_runner, MODEL, [USER])

    assert [call.message_id for call in completion_runner.model_calls] == [response_messages[0].id]


async def test_a_tool_that_middleware_brings_cannot_be_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch)
    agent = make_agent(middleware=[TodoListMiddleware()])

    with raises_because(AgentFailedError, "Cannot bind tools: only a LangChainTool"):
        await agent.run(CompletionRunner(), MODEL, [USER])

    assert requests == []


async def test_middleware_changes_what_the_model_is_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @wrap_model_call
    async def hide_add(request, handler):  # type: ignore[no-untyped-def]
        return await handler(request.override(tools=[]))

    requests = fake_litellm(monkeypatch, litellm_response("No tools."))

    await make_agent(middleware=[hide_add]).run(CompletionRunner(), MODEL, [USER], tools())

    assert "tools" not in requests[0] or not requests[0]["tools"]


async def test_the_call_limit_of_langchain_middleware_works_next_to_the_counting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("Hello there"))
    agent = make_agent(middleware=[ModelCallLimitMiddleware(run_limit=1)])

    await agent.run(completion_runner, MODEL, [USER])

    assert len(completion_runner.model_calls) == 1


async def test_the_limit_of_model_calls_counts_every_call_of_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner().with_model_call_budget(1)
    fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))  # type: ignore[arg-type]

    with pytest.raises(ModelFailedError, match=r"1 calls made, the limit is 1"):
        await make_agent().run(completion_runner, MODEL, [USER], tools())


async def test_two_middleware_of_one_class_fail_with_a_clear_error() -> None:
    agent = make_agent(
        middleware=[ModelCallLimitMiddleware(run_limit=1), ModelCallLimitMiddleware(run_limit=2)]
    )

    with raises_because(AgentFailedError, "Cannot build graph"):
        await agent.run(CompletionRunner(), MODEL, [USER])


def test_a_middleware_that_is_not_langchain_middleware_is_refused() -> None:
    with pytest.raises(ValidationError, match="middleware"):
        make_agent(middleware=["not middleware"])


async def test_the_graph_is_named_after_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    names = []

    def spy(**arguments: Any) -> Any:
        names.append(arguments["name"])
        return create_agent(**arguments)

    monkeypatch.setattr("buckwheat.agents.langchain.create_agent", spy)
    fake_litellm(monkeypatch, litellm_response("Hello there"))

    await make_agent().run(CompletionRunner(), MODEL, [USER])

    assert names == ["helper"]
