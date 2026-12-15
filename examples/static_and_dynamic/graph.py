"""The graph of the calculator, which answers and then translates into German."""

# Buckwheat calls `build_graph` in every Turn. `llm` calls the Turn's Model, and `tools` are the
# Turn's Tools: these two are dynamic. The static Model and Tools are made here.

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from buckwheat import Model
from buckwheat.agents.langgraph import LangChainModel, LangChainTool
from buckwheat.tools.python import PythonTool
from examples.static_and_dynamic.tools import add, subtract

# Static: made once. `run_turn` cannot change them.
translator = LangChainModel(Model(litellm_id="openai/gpt-5.4-mini", litellm_params={"timeout": 60}))
add_tool = LangChainTool(PythonTool(function=add))
subtract_tool = LangChainTool(PythonTool(function=subtract))


def build_graph(
    llm: BaseChatModel, tools: list[BaseTool]
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build a tool loop whose answer is then translated into German.

    Args:
        llm: The chat model of the Turn's Model.
        tools: The Tools of the Turn.

    Returns:
        The compiled graph.
    """
    # The model can use the Turn's Tools and the static ones.
    all_tools = [*tools, add_tool, subtract_tool]
    model_with_tools = llm.bind_tools(all_tools)

    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        return {"messages": [await model_with_tools.ainvoke(state["messages"])]}

    async def translate(state: MessagesState) -> dict[str, list[Any]]:
        # The static Model gets only the answer, not the conversation.
        prompt = f"Translate into German:\n{state['messages'][-1].text}"
        return {"messages": [await translator.ainvoke([HumanMessage(prompt)])]}

    builder = StateGraph(MessagesState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(all_tools))
    builder.add_node("translate", translate)
    builder.add_edge(START, "call_model")
    # Go to "tools" if the model asked for one, and translate once it has answered.
    builder.add_conditional_edges(
        "call_model", tools_condition, {"tools": "tools", END: "translate"}
    )
    builder.add_edge("tools", "call_model")
    builder.add_edge("translate", END)
    return builder.compile()
