"""LangGraph functions used by the tests: `build_graph(llm)` or `build_graph(llm, tools)`."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

import tool_samples
from buckwheat.agents.langchain_adapter.langchain_model import LangChainModel
from buckwheat.agents.langchain_adapter.langchain_tool import LangChainTool
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.exceptions import ModelFailedError
from buckwheat.model import Model
from buckwheat.tools.python import PythonTool
from fakes import SMALL

Graph = CompiledStateGraph[Any, Any, Any, Any]


def build_single(llm: BaseChatModel) -> Graph:
    """Build one node that sends the conversation to the chat model."""

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await llm.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_edge(START, "call_model")
    builder.add_edge("call_model", END)
    return builder.compile()


def make_langgraph_agent(
    function: Callable[..., Any] = build_single, **fields: Any
) -> LangGraphAgent:
    """Make a LangGraph Agent named `helper` that runs the graph the function builds."""
    return LangGraphAgent(
        instructions="Be brief.", name="helper", model=SMALL, function=function, **fields
    )


def build_single_sync(llm: BaseChatModel) -> Graph:
    """Build one node written like most LangGraph examples: a plain function that calls invoke."""

    def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [llm.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_edge(START, "call_model")
    builder.add_edge("call_model", END)
    return builder.compile()


def build_parallel_sync(llm: BaseChatModel) -> Graph:
    """Build two plain functions that run side by side, each calling the chat model with invoke."""

    def ask(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [llm.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("first", ask)
    builder.add_node("second", ask)
    builder.add_edge(START, "first")
    builder.add_edge(START, "second")
    builder.add_edge("first", END)
    builder.add_edge("second", END)
    return builder.compile()


def build_two_steps(llm: BaseChatModel) -> Graph:
    """Build a node that reasons and a node that answers, each with its own system message."""

    def make_node(task: str) -> Any:
        async def call_model(state: MessagesState) -> dict[str, list[Any]]:
            return {"messages": [await llm.ainvoke([SystemMessage(task), *state["messages"]])]}

        return call_model

    builder = StateGraph(MessagesState)
    builder.add_node("think", make_node("Think step by step and write down your reasoning."))
    builder.add_node("answer", make_node("Use the reasoning above and give only the final answer."))
    builder.add_edge(START, "think")
    builder.add_edge("think", "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def build_silent(llm: BaseChatModel) -> Graph:
    """Build one node that adds no message."""

    def nothing(state: MessagesState) -> dict[str, list[AIMessage]]:
        return {"messages": []}

    builder = StateGraph(MessagesState)
    builder.add_node("nothing", nothing)
    builder.add_edge(START, "nothing")
    builder.add_edge("nothing", END)
    return builder.compile()


def build_empty_reply(llm: BaseChatModel) -> Graph:
    """Build one node that replies with an AI message that has no text and no tool calls."""

    def reply(state: MessagesState) -> dict[str, list[AIMessage]]:
        return {"messages": [AIMessage(content="")]}

    builder = StateGraph(MessagesState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile()


def build_answers_then_checks(llm: BaseChatModel) -> Graph:
    """Build a node that answers, then one that checks the answer and adds nothing."""

    async def answer(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await llm.ainvoke(state["messages"])]}

    async def check(state: MessagesState) -> dict[str, list[Any]]:
        await llm.ainvoke(f"Is this polite? {state['messages'][-1].text}")
        return {"messages": []}

    builder = StateGraph(MessagesState)
    builder.add_node("answer", answer)
    builder.add_node("check", check)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", "check")
    builder.add_edge("check", END)
    return builder.compile()


def build_calls_but_adds_nothing(llm: BaseChatModel) -> Graph:
    """Build one node that calls the chat model and then adds no message."""

    async def call_and_drop(state: MessagesState) -> dict[str, list[AIMessage]]:
        await llm.ainvoke(state["messages"])
        return {"messages": []}

    builder = StateGraph(MessagesState)
    builder.add_node("call_and_drop", call_and_drop)
    builder.add_edge(START, "call_and_drop")
    builder.add_edge("call_and_drop", END)
    return builder.compile()


def build_fails_after_a_call(llm: BaseChatModel) -> Graph:
    """Build a node that calls the chat model, then a node that raises."""

    async def first(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await llm.ainvoke(state["messages"])]}

    def second(state: MessagesState) -> dict[str, list[AIMessage]]:
        msg = "node broke"
        raise RuntimeError(msg)

    builder = StateGraph(MessagesState)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    return builder.compile()


def build_raises(llm: BaseChatModel) -> Graph:
    """Raise from the builder's own code, before it returns a graph."""
    msg = "script bug"
    raise ValueError(msg)


def build_raises_a_package_error(llm: BaseChatModel) -> Graph:
    """Raise one of the package's own errors from the builder."""
    msg = "own error"
    raise ModelFailedError(msg)


def build_node_raises_a_package_error(llm: BaseChatModel) -> Graph:
    """Build a graph whose one node raises one of the package's own errors when it runs."""

    def reply(state: MessagesState) -> dict[str, list[AIMessage]]:
        msg = "own error"
        raise ModelFailedError(msg)

    builder = StateGraph(MessagesState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile()


def build_not_a_graph(llm: BaseChatModel) -> int:
    """Build something that is not a graph."""
    return 42


def build_not_compiled(llm: BaseChatModel) -> StateGraph[MessagesState]:
    """Build a graph and forget to compile it."""
    return StateGraph(MessagesState).add_node("n", lambda state: {"messages": []})


NOT_CALLABLE = 42


def build_trimming(llm: BaseChatModel) -> Graph:
    """Build one node that removes the first input message, then replies."""

    def trim_and_reply(state: MessagesState) -> dict[str, list[Any]]:
        first = state["messages"][0]
        return {"messages": [RemoveMessage(id=str(first.id)), AIMessage(content="the reply")]}

    builder = StateGraph(MessagesState)
    builder.add_node("trim_and_reply", trim_and_reply)
    builder.add_edge(START, "trim_and_reply")
    builder.add_edge("trim_and_reply", END)
    return builder.compile()


def build_adds_other_roles(llm: BaseChatModel) -> Graph:
    """Build one node that adds a user and a system message before its reply."""

    def reply(state: MessagesState) -> dict[str, list[Any]]:
        notes = [HumanMessage(content="a note"), SystemMessage(content="a rule")]
        return {"messages": [*notes, AIMessage(content="the reply")]}

    builder = StateGraph(MessagesState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile()


class PlainState(TypedDict):
    messages: list[Any]


def build_without_message_ids(llm: BaseChatModel) -> Graph:
    """Build one node whose state keeps messages as given, so that its reply has no id."""

    def reply(state: PlainState) -> dict[str, list[Any]]:
        return {"messages": [*state["messages"], AIMessage(content="the reply")]}

    builder = StateGraph(PlainState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile()


class QuestionAnswerState(TypedDict):
    question: str
    answer: str


def build_without_messages(llm: BaseChatModel) -> Graph:
    """Build one node over a state that has no `messages` list."""

    def answer(state: QuestionAnswerState) -> dict[str, str]:
        return {"answer": "42"}

    builder = StateGraph(QuestionAnswerState)
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def build_with_tools(llm: BaseChatModel, tools: list[BaseTool]) -> Graph:
    """Build the usual tool loop: the model answers or asks for tools, which run, and it goes on."""
    model = llm.bind_tools(tools)

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await model.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")
    return builder.compile()


def build_with_tools_after_an_option(
    llm: BaseChatModel, verbose: bool = False, tools: list[BaseTool] | None = None
) -> Graph:
    """Build the tool loop, written with `tools` as the third parameter."""
    return build_with_tools(llm, tools or [])


def build_without_parameters() -> Graph:
    """Take no parameters, so the chat model cannot be passed."""
    return build_single(None)  # type: ignore[arg-type]


def build_with_two_required_options(llm: BaseChatModel, first: int, second: int) -> Graph:
    """Take more required parameters than anybody fills in."""
    return build_single(llm)


@tool
def script_only_tool(text: str) -> str:
    """A tool the script defines itself."""
    return text


def build_with_a_plain_langchain_tool(llm: BaseChatModel) -> Graph:
    """Build a graph whose model is bound to a tool made with LangChain's `@tool`."""
    model = llm.bind_tools([script_only_tool])

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await model.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_edge(START, "call_model")
    builder.add_edge("call_model", END)
    return builder.compile()


def build_reports_the_last_tool_status(llm: BaseChatModel) -> Graph:
    """Build one node that answers with the status of the last message, which is a tool message."""

    def report(state: MessagesState) -> dict[str, list[Any]]:
        last = state["messages"][-1]
        assert isinstance(last, ToolMessage)
        return {"messages": [AIMessage(content=last.status)]}

    builder = StateGraph(MessagesState)
    builder.add_node("report", report)
    builder.add_edge(START, "report")
    builder.add_edge("report", END)
    return builder.compile()


def build_with_an_option(llm: BaseChatModel, verbose: bool = False) -> Graph:
    """Build a graph with a second parameter that is an option, not the tools."""
    if verbose is not False:
        msg = "verbose must keep its default"
        raise TypeError(msg)
    return build_single(llm)


# A chat model made once, at module level, shared by every Turn that runs these graphs.
FIXED_MODEL = Model(litellm_id="openai/gpt-4o-mini", litellm_params={"mock_response": "fixed"})
FIXED_CHAT = LangChainModel(FIXED_MODEL)


def build_fixed_then_turn_model(llm: BaseChatModel) -> Graph:
    """Build two nodes: a fixed chat model drafts, then the chat model of the Turn answers."""

    def draft(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [FIXED_CHAT.invoke(state["messages"])]}

    async def answer(state: MessagesState) -> dict[str, list[Any]]:
        ask = HumanMessage("Improve that answer.")
        return {"messages": [await llm.ainvoke([*state["messages"], ask])]}

    builder = StateGraph(MessagesState)
    builder.add_node("draft", draft)
    builder.add_node("answer", answer)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def _only_the_fixed_model(state: MessagesState) -> dict[str, list[Any]]:
    return {"messages": [FIXED_CHAT.invoke(state["messages"])]}


_STATIC_GRAPH = (
    StateGraph(MessagesState)
    .add_node("fixed", _only_the_fixed_model)
    .add_edge(START, "fixed")
    .add_edge("fixed", END)
    .compile()
)


def build_static_graph(llm: BaseChatModel) -> Graph:
    """Return a graph built once at module level; the chat model of the Turn is not used."""
    return _STATIC_GRAPH


def build_calls_from_its_own_thread(llm: BaseChatModel) -> Graph:
    """Build one node that calls a chat model from a thread that it starts itself."""

    def from_own_thread(state: MessagesState) -> dict[str, list[Any]]:
        with ThreadPoolExecutor(1) as pool:
            return {"messages": [pool.submit(FIXED_CHAT.invoke, state["messages"]).result()]}

    builder = StateGraph(MessagesState)
    builder.add_node("from_own_thread", from_own_thread)
    builder.add_edge(START, "from_own_thread")
    builder.add_edge("from_own_thread", END)
    return builder.compile()


def build_calls_from_to_thread(llm: BaseChatModel) -> Graph:
    """Build one node that calls a chat model through `asyncio.to_thread`."""

    async def from_to_thread(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await asyncio.to_thread(FIXED_CHAT.invoke, state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("from_to_thread", from_to_thread)
    builder.add_edge(START, "from_to_thread")
    builder.add_edge("from_to_thread", END)
    return builder.compile()


# A tool made once, at module level, that the Agent is not given.
STATIC_ADD = LangChainTool(PythonTool(function=tool_samples.add))


def build_with_a_static_tool_and_the_tools_of_the_turn(
    llm: BaseChatModel, tools: list[BaseTool]
) -> Graph:
    """Build the tool loop with the static tool and every tool of the Turn."""
    return build_with_tools(llm, [STATIC_ADD, *tools])
