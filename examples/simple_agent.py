"""A simple LangGraph Agent: one node that answers with the chat model, without tools."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph


def build_graph(llm: BaseChatModel) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build the graph: one node sends the conversation to the chat model.

    Args:
        llm: The chat model.

    Returns:
        The compiled graph.
    """

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await llm.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_edge(START, "call_model")
    builder.add_edge("call_model", END)
    return builder.compile()
