"""LangGraph factories used by the tests; each is a `build_graph(llm)` function."""

from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, RemoveMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

Graph = CompiledStateGraph[Any, Any, Any, Any]


def build_single(llm: BaseChatModel) -> Graph:
    """One node that sends the conversation to the chat model."""

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await llm.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_edge(START, "call_model")
    builder.add_edge("call_model", END)
    return builder.compile()


def build_single_sync(llm: BaseChatModel) -> Graph:
    """One node written the way most LangGraph examples are: a plain function that calls invoke."""

    def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [llm.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_edge(START, "call_model")
    builder.add_edge("call_model", END)
    return builder.compile()


def build_two_steps(llm: BaseChatModel) -> Graph:
    """A node that reasons and a node that answers, each with its own system message."""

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
    """One node that adds no message."""

    def nothing(state: MessagesState) -> dict[str, list[AIMessage]]:
        return {"messages": []}

    builder = StateGraph(MessagesState)
    builder.add_node("nothing", nothing)
    builder.add_edge(START, "nothing")
    builder.add_edge("nothing", END)
    return builder.compile()


def build_calls_but_adds_nothing(llm: BaseChatModel) -> Graph:
    """One node that calls the chat model and then adds no message."""

    async def call_and_drop(state: MessagesState) -> dict[str, list[AIMessage]]:
        await llm.ainvoke(state["messages"])
        return {"messages": []}

    builder = StateGraph(MessagesState)
    builder.add_node("call_and_drop", call_and_drop)
    builder.add_edge(START, "call_and_drop")
    builder.add_edge("call_and_drop", END)
    return builder.compile()


def build_fails_after_a_call(llm: BaseChatModel) -> Graph:
    """A node that calls the chat model, then a node that raises."""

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
    """A factory whose own code fails before it returns a graph."""
    msg = "script bug"
    raise ValueError(msg)


def build_not_a_graph(llm: BaseChatModel) -> int:
    """Not a graph."""
    return 42


NOT_CALLABLE = 42


def build_trimming(llm: BaseChatModel) -> Graph:
    """One node that removes the first input message, then replies."""

    def trim_and_reply(state: MessagesState) -> dict[str, list[Any]]:
        first = state["messages"][0]
        return {"messages": [RemoveMessage(id=str(first.id)), AIMessage(content="the reply")]}

    builder = StateGraph(MessagesState)
    builder.add_node("trim_and_reply", trim_and_reply)
    builder.add_edge(START, "trim_and_reply")
    builder.add_edge("trim_and_reply", END)
    return builder.compile()


def build_reply_with_a_guessable_id(llm: BaseChatModel) -> Graph:
    """One node that replies with a message whose id looks like an input id."""

    def reply(state: MessagesState) -> dict[str, list[AIMessage]]:
        return {"messages": [AIMessage(content="the reply", id="history-0")]}

    builder = StateGraph(MessagesState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    return builder.compile()


class QuestionAnswerState(TypedDict):
    question: str
    answer: str


def build_without_messages(llm: BaseChatModel) -> Graph:
    """One node over a state that has no `messages` list."""

    def answer(state: QuestionAnswerState) -> dict[str, str]:
        return {"answer": "42"}

    builder = StateGraph(QuestionAnswerState)
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile()
