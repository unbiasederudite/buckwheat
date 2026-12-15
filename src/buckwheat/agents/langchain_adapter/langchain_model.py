"""The LangChain chat model that calls a Model through a CompletionRunner."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, override

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field

from buckwheat.agents.langchain_adapter.langchain_messages import (
    from_langchain_message,
    to_langchain_reply,
)
from buckwheat.agents.langchain_adapter.langchain_tool import LangChainTool
from buckwheat.agents.langchain_adapter.turn_completion_context import (
    TurnCompletionContext,
    get_turn_completion_context,
)
from buckwheat.exceptions import AgentFailedError
from buckwheat.model import CompletionRequest, Model
from buckwheat.strict import StrictModel


class LangChainModel(BaseChatModel, StrictModel):
    """A LangChain chat model that calls a Model in the running Turn."""

    model_config = ConfigDict(frozen=False, arbitrary_types_allowed=True)  # LangChain sets fields

    model: Model
    """The Model to call."""

    # LangChain's global cache would answer from another Model's reply and skip the ledger.
    cache: Literal[False] = Field(default=False, exclude=True)
    """The LangChain cache setting; it can only be off."""

    def __init__(self, model: Model, **kwargs: Any) -> None:
        """Create the chat model.

        Args:
            model: The Model to call.
            **kwargs: LangChain's own settings of a chat model.
        """
        super().__init__(model=model, **kwargs)  # type: ignore[call-arg]

    @property
    @override
    def _llm_type(self) -> str:
        return "buckwheat-model"

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        context = get_turn_completion_context()
        completion = context.completion_runner.run(
            self._build_request(context, messages, stop, kwargs)
        )
        message = to_langchain_reply(completion.message, completion.call)
        return ChatResult(generations=[ChatGeneration(message=message)])

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        context = get_turn_completion_context()
        completion = await context.completion_runner.arun(
            self._build_request(context, messages, stop, kwargs)
        )
        message = to_langchain_reply(completion.message, completion.call)
        return ChatResult(generations=[ChatGeneration(message=message)])

    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tools to offer to the Model on every call.

        Args:
            tools: The `LangChainTool` objects to offer.
            tool_choice: The tool the Model must call: a name, `"any"`, `"required"`, `"auto"`,
                `"none"` or OpenAI's dict form; the Model chooses if omitted.
            **kwargs: Not supported; a call of the model fails if any is given.

        Returns:
            The chat model with the tools bound.

        Raises:
            AgentFailedError: If a tool is not a `LangChainTool`, or two have the same name.
        """
        offered_tools = [tool for tool in tools if isinstance(tool, LangChainTool)]
        # Also refuses `with_structured_output`, which binds its schema as a tool.
        if len(offered_tools) != len(tools):
            msg = (
                "Cannot bind tools: only a LangChainTool can be bound, "
                "so structured output is not supported"
            )
            raise AgentFailedError(msg)
        for name, count in Counter(tool.name for tool in offered_tools).items():
            if count > 1:
                msg = f"Cannot bind tools: Tool {name!r} is listed twice"
                raise AgentFailedError(msg)
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=[_to_tool_schema(tool) for tool in offered_tools], **kwargs)

    def _build_request(
        self,
        context: TurnCompletionContext,
        messages: list[BaseMessage],
        stop: list[str] | None,
        kwargs: dict[str, Any],
    ) -> CompletionRequest:
        tool_choice = kwargs.pop("tool_choice", None)
        tool_schemas = kwargs.pop("tools", [])
        if kwargs:
            msg = (
                f"Cannot call chat model: unsupported arguments ({', '.join(sorted(kwargs))}); "
                "set parameters such as temperature in the 'model_params' of the Agent or the Turn"
            )
            raise AgentFailedError(msg)
        tools = _to_bound_tools(tool_schemas)
        params: dict[str, Any] = {"stop": stop} if stop else {}
        if tool_choice is not None:
            params["tool_choice"] = _to_openai_tool_choice(tool_choice, tools)
        model = self.model.with_params(params)
        system_texts = [message.text for message in messages if isinstance(message, SystemMessage)]
        request_messages = [
            from_langchain_message(message)
            for message in messages
            if not isinstance(message, SystemMessage)
        ]
        return CompletionRequest(
            model, "\n\n".join([context.instructions, *system_texts]), request_messages, tools
        )


@dataclass(frozen=True)
class _BoundTool:  # the `ToolDefinition` of a tool bound to a call
    name: str
    description: str
    input_schema: dict[str, Any]


def _to_tool_schema(tool: LangChainTool) -> dict[str, Any]:
    # As the Tool declares it: LangChain's `convert_to_openai_tool` rewrites a schema.
    function = {"name": tool.name, "description": tool.description, "parameters": tool.args_schema}
    return {"type": "function", "function": function}


def _to_bound_tools(tool_schemas: list[dict[str, Any]]) -> dict[str, _BoundTool]:
    functions = [schema["function"] for schema in tool_schemas]
    return {
        function["name"]: _BoundTool(
            function["name"], function["description"], function["parameters"]
        )
        for function in functions
    }


def _to_openai_tool_choice(
    tool_choice: str | dict[str, Any], tools: dict[str, _BoundTool]
) -> str | dict[str, Any]:
    if isinstance(tool_choice, dict) or tool_choice in ("auto", "none", "required"):
        return tool_choice
    if tool_choice == "any":  # LangChain's word for OpenAI's "required".
        return "required"
    if tool_choice not in tools:
        msg = f"Cannot call chat model: 'tool_choice' names an unbound tool {tool_choice!r}"
        raise AgentFailedError(msg)
    return {"type": "function", "function": {"name": tool_choice}}
