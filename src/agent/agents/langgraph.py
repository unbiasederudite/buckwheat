"""LangGraph Agents, run as the graph their entrypoint builds."""

from collections.abc import Callable
from typing import Any, Literal, override
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.graph import MessagesState
from langgraph.graph.state import CompiledStateGraph
from pydantic import ConfigDict, PrivateAttr

from agent.agents.base import Agent, AgentResult
from agent.exceptions import AgentFailedError, ConfigError, describe_error
from agent.loader import load_object
from agent.messages import Message, TextPart
from agent.model import Completion, Model
from agent.usage import Usage


class ModelChat(BaseChatModel):
    """A LangChain chat model that calls the Turn's Model and totals the tokens it spends.

    Attributes:
        model: The Model of the Turn.
        instructions: The Agent's instructions, added to every call.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    model: Model
    instructions: str
    # One entry per call, appended without a lock: parallel sync nodes call from several threads.
    _usages: list[Usage] = PrivateAttr(default_factory=list)

    @property
    def usage(self) -> Usage:
        """Tokens spent by all the calls, including a failed one."""
        return sum(self._usages, Usage())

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
        model = self._model_for(stop, kwargs)
        instructions, history = self._split(messages)
        try:
            completion = model.complete(instructions, history)
        except AgentFailedError as error:
            self._usages.append(error.usage)
            raise
        return self._to_result(completion)

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        model = self._model_for(stop, kwargs)
        instructions, history = self._split(messages)
        try:
            completion = await model.acomplete(instructions, history)
        except AgentFailedError as error:
            self._usages.append(error.usage)
            raise
        return self._to_result(completion)

    def _model_for(self, stop: list[str] | None, kwargs: dict[str, Any]) -> Model:
        if kwargs:
            names = ", ".join(sorted(kwargs))
            msg = (
                f"Cannot call the chat model with {names}: "
                "set model parameters in the Agent's model_params"
            )
            raise ValueError(msg)
        return self.model.with_params({"stop": stop}) if stop else self.model

    def _split(self, messages: list[BaseMessage]) -> tuple[str, list[Message]]:
        system = [message.text for message in messages if isinstance(message, SystemMessage)]
        history = [
            _from_langchain(message)
            for message in messages
            if not isinstance(message, SystemMessage)
        ]
        return " ".join([self.instructions, *system]), history

    def _to_result(self, completion: Completion) -> ChatResult:
        self._usages.append(completion.usage)
        return ChatResult(generations=[ChatGeneration(message=_to_ai_message(completion))])


@Agent.register_plugin("langgraph")
class LangGraphAgent(Agent):
    """An Agent that runs the LangGraph graph its entrypoint builds.

    Attributes:
        entrypoint: Path `module:function` of `build_graph(llm)`, which returns a compiled graph.
    """

    entrypoint: str

    @override
    def check_setup(self) -> None:
        """Load the entrypoint to catch a wrong path.

        Raises:
            ConfigError: If the path cannot be loaded or is not callable.
        """
        self._load_entrypoint()

    @override
    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        """Run the graph once.

        Args:
            model: The Model for the Turn.
            history: All Messages so far, ending with the new user Message.

        Returns:
            The last AI Message the graph added and the Usage of its model calls.

        Raises:
            ConfigError: If the entrypoint cannot be loaded.
            AgentFailedError: If the entrypoint returns no compiled graph, the graph fails, or it
                adds no AI Message; the error carries the tokens spent.
        """
        chat = ModelChat(model=model, instructions=self.instructions)
        build_graph = self._load_entrypoint()
        try:
            graph = build_graph(chat)
        except Exception as error:
            raise _graph_failed(error, chat) from error
        if not isinstance(graph, CompiledStateGraph):
            msg = f"Cannot run entrypoint: it returned {type(graph).__name__}, not a compiled graph"
            raise AgentFailedError(msg, usage=chat.usage)
        input_messages = [_to_langchain(message) for message in history]
        try:
            state = await graph.ainvoke(MessagesState(messages=input_messages))
        except Exception as error:
            raise _graph_failed(error, chat) from error
        if "messages" not in state:
            msg = "Cannot run graph: its output has no 'messages' list"
            raise AgentFailedError(msg, usage=chat.usage)
        input_ids = {message.id for message in input_messages}
        added = [m for m in state["messages"] if m.id not in input_ids and isinstance(m, AIMessage)]
        if not added:
            msg = "Cannot run graph: it added no AI message"
            raise AgentFailedError(msg, usage=chat.usage)
        return AgentResult(response_messages=[_from_langchain(added[-1])], usage=chat.usage)

    def _load_entrypoint(self) -> Callable[[ModelChat], Any]:
        function = load_object(self.entrypoint)
        if not callable(function):
            msg = f"Invalid 'entrypoint': {self.entrypoint!r} is not callable"
            raise ConfigError(msg)
        return function  # type: ignore[no-any-return]


def _graph_failed(error: Exception, chat: ModelChat) -> AgentFailedError:
    reason = str(error) if isinstance(error, AgentFailedError) else describe_error(error)
    return AgentFailedError(f"Cannot run graph: {reason}", usage=chat.usage)


def _to_ai_message(completion: Completion) -> AIMessage:
    usage = completion.usage
    return AIMessage(
        content=completion.message.text,
        usage_metadata=UsageMetadata(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
            input_token_details=InputTokenDetails(
                cache_read=usage.cache_read_input_tokens,
                cache_creation=usage.cache_write_input_tokens,
            ),
        ),
    )


def _to_langchain(message: Message) -> AnyMessage:
    message_id = str(uuid4())
    if message.role == "assistant":
        return AIMessage(content=message.text, id=message_id)
    return HumanMessage(content=message.text, id=message_id)


def _from_langchain(message: BaseMessage) -> Message:
    role: Literal["user", "assistant"] = "assistant" if isinstance(message, AIMessage) else "user"
    return Message(role=role, parts=[TextPart(text=message.text)])
