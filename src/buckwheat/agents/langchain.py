"""The Agent that runs a LangChain agent, the loop of a model and its tools."""

from collections.abc import Mapping
from typing import Any, override

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from pydantic import ConfigDict, Field

from buckwheat.agents.base import Agent
from buckwheat.agents.langchain_adapter.graph_run import run_graph
from buckwheat.agents.langchain_adapter.langchain_model import LangChainModel
from buckwheat.agents.langchain_adapter.langchain_tool import LangChainTool
from buckwheat.exceptions import AgentFailedError
from buckwheat.message import Message
from buckwheat.model import CompletionRunner, Model
from buckwheat.tools.base import Tool

__all__ = ["LangChainAgent", "LangChainModel", "LangChainTool"]


class LangChainAgent(Agent):
    """An Agent that runs LangChain's agent loop."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    middleware: list[AgentMiddleware[Any, Any]] = Field(default_factory=list)
    """LangChain's agent middleware, in order; none if not set."""

    @override
    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        try:
            graph = create_agent(
                model=LangChainModel(model),
                tools=[LangChainTool(tool) for tool in tools.values()],
                middleware=self.middleware,
                name=self.name,
            )
        except Exception as error:
            msg = "Cannot build graph"
            raise AgentFailedError(msg) from error
        return await run_graph(graph, messages, completion_runner, self.instructions)
