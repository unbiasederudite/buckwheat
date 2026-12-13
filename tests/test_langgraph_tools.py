"""Tests of Tools inside a LangGraph Turn."""

from types import SimpleNamespace

import pytest

from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.exceptions import AgentFailedError, ConfigError
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRunner, Model
from buckwheat.model.spend import Spend
from buckwheat.tools.base import Tool
from fakes import (
    SMALL,
    by_model,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    tokens,
    usages,
    without_ids,
)

MODEL = Model(litellm_id="openai/gpt-4o")
USER = Message(role="user", parts=[TextPart(text="add 2 and 3")])


def make_agent(entrypoint: str = "sample_graphs:build_with_tools") -> LangGraphAgent:
    return LangGraphAgent(
        instructions="Be brief.", name="helper", model=SMALL, entrypoint=entrypoint
    )


def tools() -> dict[str, Tool]:
    return {"add": Tool.registry.build({"type": "python", "function": "tool_samples:add"})}


def asks_for_add(arguments: str = '{"a": 2, "b": 3}') -> SimpleNamespace:
    return litellm_response(None, tool_calls=[litellm_tool_call("c1", "add", arguments)])


async def test_the_graph_runs_the_tool_the_model_asks_for_and_the_response_holds_every_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))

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
    assert usages(by_model(completion_runner)) == {"gpt-4o": (14, 6)}


async def test_the_model_is_offered_the_tools_and_sees_the_result_on_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    requests = fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))
    configured = tools()

    await make_agent().run(completion_runner, MODEL, [USER], configured)

    assert requests[0]["tools"][0]["function"]["name"] == "add"
    assert requests[0]["tools"][0]["function"]["description"] == configured["add"].description
    assert requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "5"}
    assert requests[1]["messages"][-2]["tool_calls"][0]["id"] == "c1"


async def test_a_failing_tool_call_becomes_an_error_result_the_model_can_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add('{"a": "x"}'), litellm_response("Sorry."))

    response_messages = await make_agent().run(completion_runner, MODEL, [USER], tools())

    tool_part = response_messages[1].parts[0]
    assert isinstance(tool_part, ToolResultPart)
    assert tool_part.is_error
    assert "invalid arguments" in tool_part.text
    assert response_messages[2].text == "Sorry."


async def test_a_script_that_takes_only_the_chat_model_still_runs_with_tools_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("hello"))

    response_messages = await make_agent("sample_graphs:build_single").run(
        completion_runner, MODEL, [USER], tools()
    )

    assert without_ids(response_messages) == without_ids(
        [Message(role="assistant", parts=[TextPart(text="hello")])]
    )


async def test_a_script_binding_a_tool_that_is_not_configured_fails_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch)
    agent = make_agent("sample_graphs:build_with_unconfigured_tool")

    with pytest.raises(AgentFailedError, match="Unknown tool 'script_only_tool'"):
        await agent.run(completion_runner, MODEL, [USER], tools())


async def test_tool_messages_in_the_history_reach_the_graph_as_langchain_tool_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    requests = fake_litellm(monkeypatch)
    messages = [
        USER,
        Message(
            role="assistant",
            parts=[ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 2, "b": 3})],
        ),
        Message(role="tool", parts=[ToolResultPart(tool_call_id="c1", text="5")]),
        Message(role="assistant", parts=[TextPart(text="The sum is 5.")]),
        Message(role="user", parts=[TextPart(text="thanks")]),
    ]

    await make_agent("sample_graphs:build_single").run(completion_runner, MODEL, messages, tools())

    roles = [message["role"] for message in requests[0]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert requests[0]["messages"][2]["tool_calls"][0]["function"]["name"] == "add"


@pytest.mark.parametrize(("is_error", "status"), [(True, "error"), (False, "success")])
async def test_a_tool_result_reaches_the_graph_with_its_status(is_error: bool, status: str) -> None:
    completion_runner = CompletionRunner()
    messages = [
        USER,
        Message(
            role="assistant",
            parts=[ToolCallPart(tool_call_id="c1", tool_name="add", arguments={})],
        ),
        Message(
            role="tool", parts=[ToolResultPart(tool_call_id="c1", text="x", is_error=is_error)]
        ),
    ]
    agent = make_agent("sample_graphs:build_reports_the_last_tool_status")

    response_messages = await agent.run(completion_runner, MODEL, messages, tools())

    assert response_messages[-1].text == status


async def test_an_empty_reply_fails_the_run_but_keeps_its_spend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response(""))

    with pytest.raises(AgentFailedError, match="Cannot read response: no text"):
        await make_agent("sample_graphs:build_single").run(
            completion_runner, MODEL, [USER], tools()
        )

    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


async def test_tools_reach_a_parameter_named_tools_wherever_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))

    response_messages = await make_agent("sample_graphs:build_with_tools_after_an_option").run(
        completion_runner, MODEL, [USER], tools()
    )

    assert response_messages[1].parts[0].text == "5"  # type: ignore[union-attr]


async def test_tools_go_only_to_a_parameter_named_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("hello"))

    response_messages = await make_agent("sample_graphs:build_with_an_option").run(
        completion_runner, MODEL, [USER], tools()
    )

    assert response_messages[0].text == "hello"


async def test_a_failure_after_a_tool_ran_still_keeps_the_tokens_it_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add(), litellm_response(None))

    with pytest.raises(AgentFailedError, match="Cannot read response: no text"):
        await make_agent().run(completion_runner, MODEL, [USER], tools())

    spent = Spend(input_tokens=14, output_tokens=6)
    assert tokens(by_model(completion_runner)["gpt-4o"]) == tokens(spent)


RESERVED_NAMES = ["config", "run_manager", "runtime", "self"]


def reserved_tool(name: str) -> Tool:
    return Tool.registry.build({"type": "python", "function": f"tool_samples:takes_{name}"})


@pytest.mark.parametrize("name", RESERVED_NAMES)
def test_check_setup_rejects_a_tool_with_a_parameter_the_framework_keeps(name: str) -> None:
    agent = make_agent().model_copy(update={"tools": [reserved_tool(name)]})
    message = f"Invalid 'tools': parameter '{name}' of tool 'takes_{name}' has a reserved name"

    with pytest.raises(ConfigError, match=message):
        agent.check_setup()


@pytest.mark.parametrize("name", RESERVED_NAMES)
async def test_a_run_refuses_a_tool_with_a_parameter_the_framework_keeps(name: str) -> None:
    tool = reserved_tool(name)
    message = f"Cannot run agent: parameter '{name}' of tool 'takes_{name}' has a reserved name"

    with pytest.raises(AgentFailedError, match=message):
        await make_agent().run(CompletionRunner(), MODEL, [USER], {tool.name: tool})
