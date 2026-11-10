"""Models: the language models an Agent may use."""

import json
import math
from collections.abc import Mapping
from typing import Any, Self

from pydantic import Field
from pydantic_core import to_json

from agent.cost import Cost
from agent.exceptions import ModelFailedError
from agent.ledger import SpendLedger
from agent.messages import Message, Part, TextPart, ToolCallPart
from agent.spend import Spend
from agent.strict import StrictModel
from agent.tools.base import Tool
from agent.usage import Usage


class Model(StrictModel):
    """A language model, reached through LiteLLM.

    Attributes:
        litellm_model_id: The LiteLLM model id, such as "openai/gpt-4o-mini".
        litellm_params: Extra arguments for every LiteLLM call, such as timeouts or prices.
    """

    litellm_model_id: str
    litellm_params: dict[str, Any] = Field(default_factory=dict)

    def with_params(self, litellm_params: Mapping[str, Any]) -> Self:
        """Copy this Model with more LiteLLM arguments.

        Args:
            litellm_params: Extra arguments for every LiteLLM call; they win over the Model's own.

        Returns:
            A copy with the merged arguments.
        """
        return self.model_copy(update={"litellm_params": {**self.litellm_params, **litellm_params}})

    def complete(
        self,
        instructions: str,
        history: list[Message],
        tools: Mapping[str, Tool] | None = None,
        *,
        spend_ledger: SpendLedger,
    ) -> Message:
        """Call the Model once and wait for the reply.

        Args:
            instructions: What the Model is told to do, sent as the system message.
            history: The Messages so far, ending with the one to respond to.
            tools: The Tools the Model may call, by name.
            spend_ledger: Where the call's tokens and cost are recorded.

        Returns:
            The assistant Message.

        Raises:
            ModelFailedError: If the reply has no text and no tool call, a tool call's
                arguments are not a JSON object, or the reply cannot be read.
            Exception: LiteLLM's own errors (provider, network, timeout) pass through unchanged.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        response = litellm.completion(**self._request(instructions, history, tools))
        return _read_response(response, self.litellm_model_id, spend_ledger)

    async def acomplete(
        self,
        instructions: str,
        history: list[Message],
        tools: Mapping[str, Tool] | None = None,
        *,
        spend_ledger: SpendLedger,
    ) -> Message:
        """Call the Model once, asynchronously.

        Args:
            instructions: What the Model is told to do, sent as the system message.
            history: The Messages so far, ending with the one to respond to.
            tools: The Tools the Model may call, by name.
            spend_ledger: Where the call's tokens and cost are recorded.

        Returns:
            The assistant Message.

        Raises:
            ModelFailedError: If the reply has no text and no tool call, a tool call's
                arguments are not a JSON object, or the reply cannot be read.
            Exception: LiteLLM's own errors (provider, network, timeout) pass through unchanged.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        response = await litellm.acompletion(**self._request(instructions, history, tools))
        return _read_response(response, self.litellm_model_id, spend_ledger)

    def _request(
        self, instructions: str, history: list[Message], tools: Mapping[str, Tool] | None
    ) -> dict[str, Any]:
        messages = [{"role": "system", "content": instructions}]
        for message in history:
            messages.extend(_to_litellm_messages(message))
        # The request's own arguments come last: the parameters cannot replace them.
        request: dict[str, Any] = {
            **self.litellm_params,
            "model": self.litellm_model_id,
            "messages": messages,
        }
        if tools:
            request["tools"] = [_to_litellm_tool(name, tool) for name, tool in tools.items()]
            # Without this LiteLLM imports its MCP gateway, which needs the `mcp` package.
            request["_skip_mcp_handler"] = True
        return request


def _read_response(response: Any, requested_model_id: str, spend_ledger: SpendLedger) -> Message:
    try:
        answered_model_id = _answered_model_id(response, requested_model_id)
        usage = Usage(
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )
        spend = Spend(usage=usage, cost=_to_cost(response))
        spend_ledger.record(answered_model_id, spend)  # Before the message: a bad reply keeps it.
        return _to_message(response)
    except ModelFailedError:
        raise  # Ours: the text is safe to show.
    except Exception as error:
        msg = f"Cannot read reply: {type(error).__name__}"
        raise ModelFailedError(msg) from error


def _to_cost(response: Any) -> Cost:
    amount = response.hidden_params.get("response_cost")
    # None means LiteLLM could not price the call; so is anything that is not a real amount.
    if isinstance(amount, bool) or not isinstance(amount, int | float):
        return Cost(usd=None)
    return Cost(usd=amount if math.isfinite(amount) and amount >= 0 else None)


def _to_message(response: Any) -> Message:
    litellm_message = response.choices[0].message
    parts: list[Part] = [TextPart(text=litellm_message.content)] if litellm_message.content else []
    parts.extend(_to_tool_call_part(tool_call) for tool_call in litellm_message.tool_calls or [])
    if not parts:
        msg = "Cannot read reply: no text"
        raise ModelFailedError(msg)
    return Message(role="assistant", parts=parts)


def _answered_model_id(response: Any, requested_model_id: str) -> str:
    name = str(response.model or requested_model_id)
    return name.rpartition("/")[2] or name


def _to_tool_call_part(tool_call: Any) -> ToolCallPart:
    name = tool_call.function.name
    try:
        arguments = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        arguments = None
    if not isinstance(arguments, dict):
        msg = f"Cannot read reply: arguments of tool {name!r} are not a JSON object"
        raise ModelFailedError(msg)
    return ToolCallPart(tool_call_id=tool_call.id, tool_name=name, arguments=arguments)


def _to_litellm_tool(name: str, tool: Tool) -> dict[str, Any]:
    function = {"name": name, "description": tool.description, "parameters": tool.input_schema}
    return {"type": "function", "function": function}


def _to_litellm_messages(message: Message) -> list[dict[str, Any]]:
    if message.role == "tool":
        return [
            {"role": "tool", "tool_call_id": part.tool_call_id, "content": part.text}
            for part in message.parts
            if part.type == "tool_result"
        ]
    litellm_message: dict[str, Any] = {"role": message.role, "content": message.text}
    tool_calls = [
        {
            "id": part.tool_call_id,
            "type": "function",
            "function": {"name": part.tool_name, "arguments": to_json(part.arguments).decode()},
        }
        for part in message.parts
        if part.type == "tool_call"
    ]
    if tool_calls:
        litellm_message["tool_calls"] = tool_calls
    return [litellm_message]
