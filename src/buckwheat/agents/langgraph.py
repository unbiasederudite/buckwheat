"""The Agent that runs a LangGraph graph."""

import inspect
from collections.abc import Callable, Mapping
from typing import Any, override

from langgraph.graph.state import CompiledStateGraph, StateGraph

from buckwheat.agents.base import Agent
from buckwheat.agents.langchain_adapter.graph_run import run_graph
from buckwheat.agents.langchain_adapter.langchain_model import LangChainModel
from buckwheat.agents.langchain_adapter.langchain_tool import LangChainTool
from buckwheat.exceptions import AgentError, AgentFailedError
from buckwheat.message import Message
from buckwheat.model import CompletionRunner, Model
from buckwheat.tools.base import Tool

__all__ = ["LangChainModel", "LangChainTool", "LangGraphAgent"]


class LangGraphAgent(Agent):
    """An Agent that runs a LangGraph graph."""

    function: Callable[..., Any]
    """The function that builds the graph."""

    @override
    def check_setup(self) -> None:
        """Check that the function can be used.

        Raises:
            ValueError: If the function cannot be used.
        """
        build_graph = self.function
        try:
            arguments = {"tools": None} if _takes_tools(build_graph) else {}
            inspect.signature(build_graph).bind(None, **arguments)
        except (TypeError, ValueError) as error:
            # Never its repr, which can show the values it holds.
            named = build_graph if hasattr(build_graph, "__qualname__") else type(build_graph)
            function_name = f"{named.__module__}.{named.__qualname__}"
            msg = f"Invalid 'function': {function_name!r} cannot be called"
            raise ValueError(msg) from error

    @override
    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        graph = self._build_graph(LangChainModel(model), tools)
        return await run_graph(graph, messages, completion_runner, self.instructions)

    def _build_graph(
        self, llm: LangChainModel, tools: Mapping[str, Tool]
    ) -> CompiledStateGraph[Any]:
        build_graph = self.function
        try:
            if _takes_tools(build_graph):
                graph = build_graph(llm, tools=[LangChainTool(tool) for tool in tools.values()])
            else:
                graph = build_graph(llm)
        except AgentError:
            raise
        except Exception as error:
            msg = "Cannot build graph"
            raise AgentFailedError(msg) from error
        if not isinstance(graph, CompiledStateGraph):
            msg = f"Cannot build graph: it returned {type(graph).__name__}, not a compiled graph"
            if isinstance(graph, StateGraph):
                msg += "; call its compile() method"
            raise AgentFailedError(msg)
        return graph


def _takes_tools(build_graph: Callable[..., Any]) -> bool:
    return "tools" in inspect.signature(build_graph).parameters
