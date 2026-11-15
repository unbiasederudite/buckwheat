"""LangGraph Agents, run as the graph their entrypoint builds."""

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, override
from uuid import uuid4

from langchain_core.caches import BaseCache
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.tool import ToolCall
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import MessagesState
from langgraph.graph.state import CompiledStateGraph
from pydantic import ConfigDict, Field

from agent.agents.base import Agent
from agent.exceptions import (
    AgentFailedError,
    ConfigError,
    ModelFailedError,
    ToolFailedError,
    describe_error,
)
from agent.ledger import SpendLedger
from agent.loader import load_function
from agent.messages import Message, Part, TextPart, ToolCallPart, ToolResultPart
from agent.model import Model
from agent.tools.base import Tool


class ModelChat(BaseChatModel):
    """A LangChain chat model that calls the Turn's Model and records what it spends.

    Attributes:
        model: The Model of the Turn.
        instructions: The Agent's instructions, added to every call.
        spend_ledger: Where every call records its tokens and cost.
        tools: The configured Tools a script may bind, by name.
    """

    model_config = ConfigDict(
        extra="forbid", hide_input_in_errors=True, arbitrary_types_allowed=True
    )

    model: Model
    instructions: str
    spend_ledger: SpendLedger
    tools: dict[str, Tool] = Field(default_factory=dict)
    # LangChain's global cache would answer from another Model's reply and skip the SpendLedger.
    cache: BaseCache | bool | None = Field(default=False, exclude=True)

    @property
    @override
    def _llm_type(self) -> str:
        return "agent-model"

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        model, tools = self._prepare(stop, kwargs)
        instructions, history = self._split(messages)
        message = model.complete(instructions, history, tools, spend_ledger=self.spend_ledger)
        return _to_result(message)

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        model, tools = self._prepare(stop, kwargs)
        instructions, history = self._split(messages)
        message = await model.acomplete(
            instructions, history, tools, spend_ledger=self.spend_ledger
        )
        return _to_result(message)

    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Offer tools to the Model on every call of the returned chat model.

        Args:
            tools: The tools to offer; each must be one of the configured Tools, by name.
            tool_choice: Not supported; it is rejected when the chat model is called.
            **kwargs: Not supported; they are rejected when the chat model is called.

        Returns:
            The chat model bound to the tools.
        """
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs)

    def _prepare(
        self, stop: list[str] | None, kwargs: dict[str, Any]
    ) -> tuple[Model, dict[str, Tool]]:
        bound = kwargs.pop("tools", [])
        tools: dict[str, Tool] = {}
        for bound_tool in bound:
            tool_name = bound_tool["function"]["name"]
            if tool_name not in self.tools:
                msg = f"Tool {tool_name!r} is not configured"
                raise AgentFailedError(msg)
            tools[tool_name] = self.tools[tool_name]
        if kwargs:
            names = ", ".join(sorted(kwargs))
            msg = (
                f"Cannot call the chat model with {names}: "
                "set model parameters in the Agent's model_params"
            )
            raise AgentFailedError(msg)
        return (self.model.with_params({"stop": stop}) if stop else self.model), tools

    def _split(self, messages: list[BaseMessage]) -> tuple[str, list[Message]]:
        system = [message.text for message in messages if isinstance(message, SystemMessage)]
        history = [
            _from_langchain(message)
            for message in messages
            if not isinstance(message, SystemMessage)
        ]
        return " ".join([self.instructions, *system]), history


@Agent.register_plugin("langgraph")
class LangGraphAgent(Agent):
    """An Agent that runs the LangGraph graph its entrypoint builds.

    Attributes:
        entrypoint: Path `module:function` of `build_graph(llm)` or `build_graph(llm, tools)`,
            which returns a compiled graph; `tools` is a list of LangChain tools, passed only to a
            function with a parameter named `tools`.
    """

    entrypoint: str

    @override
    def check_setup(self) -> None:
        """Load the entrypoint and check that it can be called with the chat model.

        Raises:
            ConfigError: If the path cannot be loaded, is not callable, or cannot be called with the
                chat model (and `tools` when it has that parameter).
        """
        build_graph = load_function(self.entrypoint, "entrypoint")
        try:
            arguments = {"tools": None} if _takes_tools(build_graph) else {}
            inspect.signature(build_graph).bind(None, **arguments)
        except (TypeError, ValueError) as error:
            msg = f"Invalid 'entrypoint': {self.entrypoint!r} cannot be called: {error}"
            raise ConfigError(msg) from error

    @override
    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        chat = ModelChat(
            model=model,
            instructions=self.instructions,
            spend_ledger=spend_ledger,
            tools=dict(tools),
        )
        build_graph = load_function(self.entrypoint, "entrypoint")
        try:
            if _takes_tools(build_graph):
                graph = build_graph(
                    chat, tools=[_to_langchain_tool(*item) for item in tools.items()]
                )
            else:
                graph = build_graph(chat)
        except Exception as error:
            raise _graph_failed(error) from error
        if not isinstance(graph, CompiledStateGraph):
            msg = f"Cannot run entrypoint: it returned {type(graph).__name__}, not a compiled graph"
            raise AgentFailedError(msg)
        input_messages = [item for message in history for item in _to_langchain_messages(message)]
        input_ids = {message.id for message in input_messages}
        try:
            state = await graph.ainvoke(MessagesState(messages=input_messages))
        except Exception as error:
            raise _graph_failed(error) from error
        if "messages" not in state:
            msg = "Cannot run graph: its output has no 'messages' list"
            raise AgentFailedError(msg)
        added = _added(state, input_ids)
        if not any(isinstance(message, AIMessage) for message in added):
            msg = "Cannot run graph: it added no AI message"
            raise AgentFailedError(msg)
        return _kept(added)


def _takes_tools(build_graph: Callable[..., Any]) -> bool:
    return "tools" in inspect.signature(build_graph).parameters


def _graph_failed(error: Exception) -> AgentFailedError:
    ours = isinstance(error, AgentFailedError | ModelFailedError)  # Their text is safe to show.
    reason = str(error) if ours else describe_error(error)
    return AgentFailedError(f"Cannot run graph: {reason}")


def _to_result(message: Message) -> ChatResult:
    ai_message = AIMessage(content=message.text, tool_calls=_tool_calls(message))
    return ChatResult(generations=[ChatGeneration(message=ai_message)])


def _added(state: dict[str, Any], input_ids: set[str | None]) -> list[AIMessage | ToolMessage]:
    return [
        message
        for message in state["messages"]
        if message.id not in input_ids and isinstance(message, AIMessage | ToolMessage)
    ]


def _kept(added: list[AIMessage | ToolMessage]) -> list[Message]:
    last_ai = next((message for message in reversed(added) if isinstance(message, AIMessage)), None)
    kept = [
        message
        for message in added
        if message is last_ai
        or isinstance(message, ToolMessage)
        or (isinstance(message, AIMessage) and message.tool_calls)
    ]
    return [_from_langchain(message) for message in kept]


def _to_langchain_tool(name: str, tool: Tool) -> StructuredTool:
    async def run(**arguments: Any) -> str:
        try:
            return await tool.call(arguments)
        except ToolFailedError as error:
            raise ToolException(str(error)) from error

    return StructuredTool(
        name=name,
        description=tool.description,
        args_schema=tool.input_schema,
        coroutine=run,
        handle_tool_error=True,
    )


def _tool_calls(message: Message) -> list[ToolCall]:
    return [
        ToolCall(name=part.tool_name, args=part.arguments, id=part.tool_call_id, type="tool_call")
        for part in message.parts
        if part.type == "tool_call"
    ]


def _to_langchain_messages(message: Message) -> list[AnyMessage]:
    if message.role == "tool":
        return [
            ToolMessage(
                content=part.text,
                tool_call_id=part.tool_call_id,
                status="error" if part.is_error else "success",
                id=str(uuid4()),
            )
            for part in message.parts
            if part.type == "tool_result"
        ]
    message_id = str(uuid4())
    if message.role == "assistant":
        return [AIMessage(content=message.text, tool_calls=_tool_calls(message), id=message_id)]
    return [HumanMessage(content=message.text, id=message_id)]


def _from_langchain(message: BaseMessage) -> Message:
    if isinstance(message, ToolMessage):
        result = ToolResultPart(
            tool_call_id=message.tool_call_id,
            text=message.text,
            is_error=message.status == "error",
        )
        return Message(role="tool", parts=[result])
    if not isinstance(message, AIMessage):
        return Message(role="user", parts=[TextPart(text=message.text)])
    calls: list[Part] = [
        ToolCallPart(tool_call_id=call["id"] or "", tool_name=call["name"], arguments=call["args"])
        for call in message.tool_calls
    ]
    parts: list[Part] = [TextPart(text=message.text)] if message.text or not calls else []
    return Message(role="assistant", parts=[*parts, *calls])
