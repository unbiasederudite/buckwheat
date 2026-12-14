"""The graph of the quick start: LangGraph code, which a `LangGraphAgent` runs."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def build_graph(
    llm: BaseChatModel, tools: list[BaseTool]
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build the graph: the chat model answers, and a node runs the tools it asks for.

    Args:
        llm: The chat model.
        tools: The tools, possibly none.

    Returns:
        The compiled graph.
    """
    model_with_tools = llm.bind_tools(tools)

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await model_with_tools.ainvoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")
    return builder.compile()
