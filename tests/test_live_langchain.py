"""Real calls: a LangChainAgent, and graphs that make their own chat models and tools."""

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from langchain.agents.middleware import wrap_model_call
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

import tool_samples
from buckwheat.agents.langchain import LangChainAgent, LangChainModel, LangChainTool
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.tools.python import PythonTool
from fakes import AgentSession, by_model, make_session, python_tool
from live_support import LIVE, PARAMS, SMALL, tool_calls, tool_results

pytestmark = LIVE

INSTRUCTIONS = "Follow the user's instructions exactly. Be brief."


async def langchain_session(tools: list[Any] | None = None, **fields: Any) -> AgentSession:
    agent = LangChainAgent(
        name="helper",
        instructions=INSTRUCTIONS,
        model=SMALL,
        model_params=PARAMS,
        tools=[python_tool("greet")] if tools is None else tools,
        **fields,
    )
    return await make_session(agent)


async def test_a_langchain_agent_answers_and_counts_the_tokens() -> None:
    session = await langchain_session([])

    turn = await session.run_turn("Reply with the single word: pong.")

    assert [message.role for message in turn.response_messages] == ["assistant"]
    assert turn.response_messages[0].text.strip()
    [model_id] = by_model(turn)
    assert model_id.startswith("gpt-6-luna")
    assert turn.spend.input_tokens > 0
    assert turn.spend.output_tokens > 0
    assert turn.spend.cost_usd is not None
    assert turn.spend.cost_usd > 0


async def test_the_tools_of_a_turn_replace_the_tools_of_a_langchain_agent_for_that_turn() -> None:
    session = await langchain_session()  # its own Tool is greet

    with_add = await session.run_turn(
        "Use the add tool to add 2 and 3. Answer with the number.", tools=[python_tool("add")]
    )
    with_greet = await session.run_turn("Use the greet tool to greet Ada.")

    assert [call.tool_name for call in tool_calls(with_add)] == ["add"]
    assert [result.text for result in tool_results(with_add)] == ["5"]
    assert [call.tool_name for call in tool_calls(with_greet)] == ["greet"]  # back to the Agent's


async def test_the_next_turn_of_a_langchain_agent_sees_the_tool_exchange_of_the_last() -> None:
    session = await langchain_session([python_tool("add")])
    await session.run_turn("Use the add tool to add 2 and 3.")

    turn = await session.run_turn("What number did the tool return? Answer with the number only.")

    assert "5" in turn.response_messages[-1].text  # a real API accepted the replayed tool messages


async def test_middleware_decides_which_tools_the_real_model_is_offered() -> None:
    @wrap_model_call
    async def hide_add(
        request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:  # LangChain's request and response types
        return await handler(request.override(tools=[]))

    session = await langchain_session([python_tool("add")], middleware=[hide_add])

    turn = await session.run_turn(
        "Add 2 and 3 with the add tool if you have it. Else say: no tool."
    )

    assert tool_calls(turn) == []
    assert turn.response_messages[-1].text.strip()


OWN_ADD = LangChainTool(PythonTool(function=tool_samples.add))
OWN_CHAT = LangChainModel(SMALL.with_params(PARAMS))


def build_own_graph(llm: BaseChatModel) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build a tool loop that ignores `llm`: a chat model and a tool that the script made."""
    model_with_tools = OWN_CHAT.bind_tools([OWN_ADD])

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await model_with_tools.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode([OWN_ADD]))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")
    return builder.compile()


async def test_a_graph_can_use_a_chat_model_and_a_tool_that_it_made_itself() -> None:
    agent = LangGraphAgent(
        name="helper",
        instructions=INSTRUCTIONS,
        model=SMALL,
        function=build_own_graph,
    )
    session = await make_session(agent)

    turn = await session.run_turn("Use the add tool to add 2 and 3. Answer with the number.")

    assert [call.arguments for call in tool_calls(turn)] == [{"a": 2, "b": 3}]
    assert [result.text for result in tool_results(turn)] == ["5"]
    assert "5" in turn.response_messages[-1].text
    [model_id] = by_model(turn)
    assert model_id.startswith("gpt-6-luna")
    assert turn.spend.input_tokens > 0
    assert len(turn.model_calls) == 2


@pytest.mark.parametrize("tools", [[], [python_tool("greet")]])
async def test_a_langchain_agent_with_or_without_tools_answers_a_plain_question(
    tools: list[Any],
) -> None:
    session = await langchain_session(tools)

    turn = await session.run_turn("Reply with the single word: pong.")

    assert "pong" in turn.response_messages[-1].text.lower()
    assert tool_calls(turn) == []
