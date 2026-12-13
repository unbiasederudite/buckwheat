"""The `langgraph` Agent plugin."""

import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, override
from uuid import uuid4

from langchain_core.caches import BaseCache
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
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

from buckwheat.agents.base import Agent
from buckwheat.exceptions import (
    AgentFailedError,
    ConfigError,
    ToolFailedError,
    describe_error,
)
from buckwheat.loader import name_function, resolve_function
from buckwheat.message import Message, MessagePart, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from buckwheat.tools.base import Tool

# LangChain keeps these for itself: a tool may never get their values.
_RESERVED_NAMES = frozenset({"config", "run_manager", "runtime", "self"})


class ModelChat(BaseChatModel):
    """A LangChain chat model that calls a Model and records what it spends."""

    model_config = ConfigDict(
        extra="forbid", hide_input_in_errors=True, arbitrary_types_allowed=True
    )

    completion_runner: CompletionRunner
    """What calls a Model and records each call."""

    model: Model
    """The Model to call."""

    instructions: str
    """The instructions added to every call."""

    tools: dict[str, Tool] = Field(default_factory=dict)
    """The Tools that may be bound, by name."""

    # LangChain's global cache would answer from another Model's reply and skip the ledger.
    cache: BaseCache | bool | None = Field(default=False, exclude=True)
    """The LangChain cache setting; off by default."""

    @property
    @override
    def _llm_type(self) -> str:
        return "agent-model"

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        model, tools = self._prepare(stop, kwargs)
        instructions, reply_to = self._split(messages)
        completion = self.completion_runner.run(
            CompletionRequest(model, instructions, reply_to, tools)
        )
        return _to_result(completion.message)

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        model, tools = self._prepare(stop, kwargs)
        instructions, reply_to = self._split(messages)
        completion = await self.completion_runner.arun(
            CompletionRequest(model, instructions, reply_to, tools)
        )
        return _to_result(completion.message)

    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Offer tools to the Model on every call.

        Args:
            tools: The tools to offer, each named like one of `self.tools`.
            tool_choice: Not supported.
            **kwargs: Not supported.

        Returns:
            The chat model with the tools bound.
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
                msg = f"Unknown tool {tool_name!r}"
                raise AgentFailedError(msg)
            tools[tool_name] = self.tools[tool_name]
        if kwargs:
            argument_names = ", ".join(sorted(kwargs))
            msg = f"Cannot call the chat model: unsupported arguments ({argument_names})"
            raise AgentFailedError(msg)
        return (self.model.with_params({"stop": stop}) if stop else self.model), tools

    def _split(self, messages: list[BaseMessage]) -> tuple[str, list[Message]]:
        system = [message.text for message in messages if isinstance(message, SystemMessage)]
        reply_to = [
            _from_langchain(message)
            for message in messages
            if not isinstance(message, SystemMessage)
        ]
        return " ".join([self.instructions, *system]), reply_to


@Agent.registry.register("langgraph")
class LangGraphAgent(Agent):
    """An Agent that runs a LangGraph graph."""

    entrypoint: str | Callable[..., Any]
    """The function that builds the graph, or its path as `module:function`."""

    @override
    def check_setup(self) -> None:
        """Check that the entrypoint and the Tools can be used.

        Raises:
            ConfigError: If the entrypoint cannot be used, or a Tool has a reserved parameter name.
        """
        if (problem := _find_reserved_parameter(self.tools)) is not None:
            msg = f"Invalid 'tools': {problem}"
            raise ConfigError(msg)
        build_graph = resolve_function(self.entrypoint, "entrypoint")
        try:
            arguments = {"tools": None} if _takes_tools(build_graph) else {}
            inspect.signature(build_graph).bind(None, **arguments)
        except (TypeError, ValueError) as error:
            msg = (
                f"Invalid 'entrypoint': {name_function(self.entrypoint)!r} cannot be called "
                f"(Caused by {describe_error(error, show_message=True)})"
            )
            raise ConfigError(msg) from error

    @override
    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        if (problem := _find_reserved_parameter(tools.values())) is not None:
            msg = f"Cannot run agent: {problem}"
            raise AgentFailedError(msg)
        chat = ModelChat(
            completion_runner=completion_runner,
            model=model,
            instructions=self.instructions,
            tools=dict(tools),
        )
        build_graph = resolve_function(self.entrypoint, "entrypoint")
        try:
            if _takes_tools(build_graph):
                graph = build_graph(
                    chat, tools=[_to_langchain_tool(tool) for tool in tools.values()]
                )
            else:
                graph = build_graph(chat)
        except Exception as error:
            raise _graph_failed(error) from error
        if not isinstance(graph, CompiledStateGraph):
            msg = f"Cannot run entrypoint: it returned {type(graph).__name__}, not a compiled graph"
            raise AgentFailedError(msg)
        input_messages = [item for message in messages for item in _to_langchain_messages(message)]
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
        return [_from_langchain(message) for message in added]


def _find_reserved_parameter(tools: Iterable[Tool]) -> str | None:
    for tool in tools:
        for parameter_name in tool.input_schema.get("properties", {}):
            if parameter_name in _RESERVED_NAMES:
                return f"parameter {parameter_name!r} of tool {tool.name!r} has a reserved name"
    return None


def _takes_tools(build_graph: Callable[..., Any]) -> bool:
    return "tools" in inspect.signature(build_graph).parameters


def _graph_failed(error: Exception) -> AgentFailedError:
    msg = f"Cannot run graph (Caused by {describe_error(error)})"
    return AgentFailedError(msg)


def _to_result(message: Message) -> ChatResult:
    ai_message = AIMessage(content=message.text, tool_calls=_tool_calls(message), id=message.id)
    return ChatResult(generations=[ChatGeneration(message=ai_message)])


def _added(state: dict[str, Any], input_ids: set[str | None]) -> list[AIMessage | ToolMessage]:
    return [
        message
        for message in state["messages"]
        if message.id not in input_ids and isinstance(message, AIMessage | ToolMessage)
    ]


def _to_langchain_tool(tool: Tool) -> StructuredTool:
    async def run(**arguments: Any) -> str:
        try:
            return await tool.call(arguments)
        except ToolFailedError as error:
            raise ToolException(describe_error(error)) from error

    return StructuredTool(
        name=tool.name,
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
    calls: list[MessagePart] = [
        ToolCallPart(tool_call_id=call["id"] or "", tool_name=call["name"], arguments=call["args"])
        for call in message.tool_calls
    ]
    parts: list[MessagePart] = [TextPart(text=message.text)] if message.text or not calls else []
    # A graph whose state doesn't add ids can return a message without one.
    message_id = message.id or uuid4().hex
    return Message(id=message_id, role="assistant", parts=[*parts, *calls])
