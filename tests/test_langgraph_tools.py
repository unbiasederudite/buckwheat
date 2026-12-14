"""A LangGraphAgent offers its Tools to the chat model and runs the ones the model asks for."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import sample_graphs
import tool_samples
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.exceptions import AgentFailedError
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRunner, Model
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool
from error_support import raises_because
from fakes import (
    SMALL,
    TimeoutRaisingTool,
    by_model,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    tokens_by_model,
    without_ids,
)
from sample_graphs import make_langgraph_agent

MODEL = Model(litellm_id="openai/gpt-4o")
USER = Message(role="user", parts=[TextPart(text="add 2 and 3")])


def tools() -> dict[str, Tool]:
    return {"add": PythonTool(function=tool_samples.add)}


def asks_for_add(arguments: str = '{"a": 2, "b": 3}') -> SimpleNamespace:
    return litellm_response(None, tool_calls=[litellm_tool_call("c1", "add", arguments)])


async def test_the_graph_runs_the_tool_the_model_asks_for_and_the_response_holds_every_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))

    response_messages = await make_langgraph_agent(sample_graphs.build_with_tools).run(
        completion_runner, MODEL, [USER], tools()
    )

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


async def test_the_model_is_offered_the_tools_and_sees_the_result_on_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    requests = fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))
    offered = tools()

    await make_langgraph_agent(sample_graphs.build_with_tools).run(
        completion_runner, MODEL, [USER], offered
    )

    assert requests[0]["tools"][0]["function"]["name"] == "add"
    assert requests[0]["tools"][0]["function"]["description"] == offered["add"].description
    parameters = requests[0]["tools"][0]["function"]["parameters"]
    assert set(parameters["properties"]) == set(offered["add"].input_schema["properties"])
    assert requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "5"}
    assert requests[1]["messages"][-2]["tool_calls"][0]["id"] == "c1"


async def test_the_description_of_a_tool_reaches_the_model_as_the_tool_gives_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("ok"))
    offered = {"raises": TimeoutRaisingTool(name="raises")}

    await make_langgraph_agent(sample_graphs.build_with_tools).run(
        CompletionRunner(), MODEL, [USER], offered
    )

    function = requests[0]["tools"][0]["function"]
    assert (function["name"], function["description"]) == ("raises", "Raises a timeout.")


async def test_a_failing_tool_call_becomes_an_error_result_the_model_can_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add('{"a": "x"}'), litellm_response("Sorry."))

    response_messages = await make_langgraph_agent(sample_graphs.build_with_tools).run(
        completion_runner, MODEL, [USER], tools()
    )

    tool_part = response_messages[1].parts[0]
    assert isinstance(tool_part, ToolResultPart)
    assert tool_part.is_error
    assert "invalid arguments" in tool_part.text
    assert response_messages[2].text == "Sorry."


async def test_a_script_that_takes_only_the_chat_model_still_runs_with_tools_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("hello"))

    response_messages = await make_langgraph_agent(sample_graphs.build_single).run(
        completion_runner, MODEL, [USER], tools()
    )

    assert without_ids(response_messages) == without_ids(
        [Message(role="assistant", parts=[TextPart(text="hello")])]
    )


async def test_a_script_binding_a_tool_that_is_not_offered_fails_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch)
    agent = make_langgraph_agent(sample_graphs.build_with_unoffered_tool)

    with raises_because(
        AgentFailedError, "Cannot call the chat model: unknown tool 'script_only_tool'"
    ):
        await agent.run(completion_runner, MODEL, [USER], tools())


async def test_tool_messages_in_the_input_reach_the_graph_as_langchain_tool_messages(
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

    await make_langgraph_agent(sample_graphs.build_single).run(
        completion_runner, MODEL, messages, tools()
    )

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
    agent = make_langgraph_agent(sample_graphs.build_reports_the_last_tool_status)

    response_messages = await agent.run(completion_runner, MODEL, messages, tools())

    assert response_messages[-1].text == status


async def test_tools_reach_a_parameter_named_tools_wherever_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, asks_for_add(), litellm_response("The sum is 5."))

    response_messages = await make_langgraph_agent(
        sample_graphs.build_with_tools_after_an_option
    ).run(completion_runner, MODEL, [USER], tools())

    assert response_messages[1].parts[0].text == "5"  # type: ignore[union-attr]


async def test_tools_go_only_to_a_parameter_named_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("hello"))

    response_messages = await make_langgraph_agent(sample_graphs.build_with_an_option).run(
        completion_runner, MODEL, [USER], tools()
    )

    assert response_messages[0].text == "hello"


RESERVED_NAMES = ["config", "run_manager", "runtime", "self"]


def reserved_tool(name: str) -> Tool:
    return PythonTool(function=getattr(tool_samples, f"takes_{name}"))


@pytest.mark.parametrize("name", RESERVED_NAMES)
def test_an_agent_is_refused_a_tool_with_a_parameter_the_framework_keeps(name: str) -> None:
    message = f"Invalid 'tools': parameter '{name}' of tool 'takes_{name}' has a reserved name"

    with pytest.raises(ValidationError, match=message):
        LangGraphAgent(
            instructions="Be brief.",
            name="helper",
            model=SMALL,
            entrypoint=sample_graphs.build_with_tools,
            tools=[reserved_tool(name)],
        )


@pytest.mark.parametrize("name", RESERVED_NAMES)
async def test_a_run_refuses_a_tool_with_a_parameter_the_framework_keeps(name: str) -> None:
    tool = reserved_tool(name)
    message = f"Cannot run agent: parameter '{name}' of tool 'takes_{name}' has a reserved name"

    with pytest.raises(AgentFailedError, match=message):
        await make_langgraph_agent(sample_graphs.build_with_tools).run(
            CompletionRunner(), MODEL, [USER], {tool.name: tool}
        )
