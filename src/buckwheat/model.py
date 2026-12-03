"""The Model and its calls."""

import asyncio
import json
import logging
import math
import time
from collections.abc import Mapping
from typing import Any, Self

from pydantic import Field
from pydantic_core import to_json

from buckwheat.cost import Cost
from buckwheat.exceptions import ModelFailedError, describe_error
from buckwheat.ledger import SpendLedger
from buckwheat.logs import current_turn_fields, milliseconds_since
from buckwheat.messages import Message, Part, TextPart, ToolCallPart
from buckwheat.spend import Spend
from buckwheat.strict import StrictModel
from buckwheat.tools.base import Tool
from buckwheat.usage import Usage

logger = logging.getLogger(__name__)

# The finish reasons (OpenAI's, as LiteLLM maps them) after which a reply is not a usable answer.
_UNFINISHED_REASONS = {
    "length": "cut off by the token limit",
    "content_filter": "withheld by the provider",
}


class Model(StrictModel):
    """A language model."""

    litellm_model_id: str
    """The LiteLLM model id, such as `openai/gpt-4o-mini`."""

    litellm_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for every LiteLLM call, such as timeouts or prices."""

    context_window: int | None = Field(default=None, gt=0, strict=True)
    """The most input tokens the Model accepts; LiteLLM's figure if not set."""

    def with_params(self, litellm_params: Mapping[str, Any]) -> Self:
        """Copy the Model with more arguments.

        Args:
            litellm_params: The arguments to add; they replace ones of the same name.

        Returns:
            The new Model.
        """
        return self.model_copy(update={"litellm_params": {**self.litellm_params, **litellm_params}})

    def get_context_window(self) -> int | None:
        """Get the most input tokens the Model accepts.

        Returns:
            `context_window` if set, else LiteLLM's figure; None if unknown.
        """
        if self.context_window is not None:
            return self.context_window
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        try:
            return litellm.get_model_info(self.litellm_model_id).get("max_input_tokens")
        except litellm.exceptions.ModelNotMappedError:
            return None

    def complete(
        self,
        instructions: str,
        history: list[Message],
        tools: Mapping[str, Tool] | None = None,
        *,
        spend_ledger: SpendLedger,
    ) -> Message:
        """Call the Model once.

        Args:
            instructions: What the Model is told to do.
            history: The Messages to reply to, oldest first.
            tools: The Tools that may be called, by name; none if omitted.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            The assistant Message.

        Raises:
            ModelFailedError: If the call limit is reached or the reply cannot be used.
            Exception: LiteLLM's errors pass through unchanged.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        _check_calls_left(spend_ledger)
        started = time.monotonic()
        try:
            response = litellm.completion(**self._request(instructions, history, tools))
        except Exception as error:
            logger.warning(
                "model_call_finished",
                extra={
                    **current_turn_fields(),
                    "status": "failed",
                    "requested_model_id": self.litellm_model_id,
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            raise
        return _read_response(response, self.litellm_model_id, spend_ledger, started)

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
            instructions: What the Model is told to do.
            history: The Messages to reply to, oldest first.
            tools: The Tools that may be called, by name; none if omitted.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            The assistant Message.

        Raises:
            ModelFailedError: If the call limit is reached or the reply cannot be used.
            Exception: LiteLLM's errors pass through unchanged.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        _check_calls_left(spend_ledger)
        started = time.monotonic()
        try:
            response = await litellm.acompletion(**self._request(instructions, history, tools))
        except asyncio.CancelledError:
            logger.debug(
                "model_call_finished",
                extra={
                    **current_turn_fields(),
                    "status": "cancelled",
                    "requested_model_id": self.litellm_model_id,
                    "duration_ms": milliseconds_since(started),
                },
            )
            raise
        except Exception as error:
            logger.warning(
                "model_call_finished",
                extra={
                    **current_turn_fields(),
                    "status": "failed",
                    "requested_model_id": self.litellm_model_id,
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            raise
        return _read_response(response, self.litellm_model_id, spend_ledger, started)

    def _request(
        self, instructions: str, history: list[Message], tools: Mapping[str, Tool] | None
    ) -> dict[str, Any]:
        messages = [{"role": "system", "content": instructions}]
        for message in history:
            messages.extend(_to_litellm_messages(message))
        messages = _merge_user_messages(messages)  # Some providers refuse two in a row.
        # The request's own arguments come last: the parameters cannot replace them.
        request: dict[str, Any] = {
            **self.litellm_params,
            "model": self.litellm_model_id,
            "messages": messages,
        }
        if tools:
            request["tools"] = [
                _to_litellm_tool(tool_name, tool) for tool_name, tool in tools.items()
            ]
            # Without this LiteLLM imports its MCP gateway, which needs the `mcp` package.
            request["_skip_mcp_handler"] = True
        return request


def _check_calls_left(spend_ledger: SpendLedger) -> None:
    max_calls = spend_ledger.max_calls
    calls_left = spend_ledger.calls_left
    if max_calls is not None and calls_left is not None and calls_left <= 0:
        msg = (
            f"Cannot call model: {max_calls - calls_left} calls made in this Turn, "
            f"the limit is {max_calls}"
        )
        raise ModelFailedError(msg)


def _read_response(
    response: Any, requested_model_id: str, spend_ledger: SpendLedger, started: float
) -> Message:
    reply_fields: dict[str, Any] = {}  # What is known of the reply, also if it cannot be used.
    try:
        try:
            answered_model_id = _answered_model_id(response, requested_model_id)
            usage = Usage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )
            spend = Spend(usage=usage, cost=_to_cost(response))
            spend_ledger.record(answered_model_id, spend)  # Before the message: kept if it is bad.
            reply_fields.update(
                answered_model_id=answered_model_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=spend.cost.usd,
            )
            reply_fields["finish_reason"] = response.choices[0].finish_reason
            message = _to_message(response)
        except ModelFailedError:
            raise  # Already a ModelFailedError: not wrapped again.
        except Exception as error:
            msg = f"Cannot read reply (Caused by {describe_error(error)})"
            raise ModelFailedError(msg) from error
    except ModelFailedError as error:
        logger.warning(
            "model_call_finished",
            extra={
                **current_turn_fields(),
                "status": "failed",
                "requested_model_id": requested_model_id,
                **reply_fields,
                "duration_ms": milliseconds_since(started),
            },
            exc_info=error,
        )
        raise
    logger.debug(
        "model_call_finished",
        extra={
            **current_turn_fields(),
            "status": "completed",
            "requested_model_id": requested_model_id,
            **reply_fields,
            "duration_ms": milliseconds_since(started),
        },
    )
    return message


def _to_cost(response: Any) -> Cost:
    amount = response.hidden_params.get("response_cost")
    # The cost is unknown if LiteLLM gives None or anything that is not a real amount.
    if isinstance(amount, bool) or not isinstance(amount, int | float):
        return Cost(usd=None)
    return Cost(usd=amount if math.isfinite(amount) and amount >= 0 else None)


def _to_message(response: Any) -> Message:
    choice = response.choices[0]
    problem = _UNFINISHED_REASONS.get(choice.finish_reason)
    if problem is not None:
        msg = f"Cannot read reply: {problem}"
        raise ModelFailedError(msg)
    litellm_message = choice.message
    parts: list[Part] = [TextPart(text=litellm_message.content)] if litellm_message.content else []
    parts.extend(_to_tool_call_part(tool_call) for tool_call in litellm_message.tool_calls or [])
    if not parts:
        msg = "Cannot read reply: no text"
        raise ModelFailedError(msg)
    return Message(role="assistant", parts=parts)


def _answered_model_id(response: Any, requested_model_id: str) -> str:
    model_id = str(response.model or requested_model_id)
    return model_id.rpartition("/")[2] or model_id


def _to_tool_call_part(tool_call: Any) -> ToolCallPart:
    try:
        arguments = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        arguments = None
    if not isinstance(arguments, dict):
        msg = "Cannot read reply: the arguments of a tool call are not a JSON object"
        raise ModelFailedError(msg)
    return ToolCallPart(
        tool_call_id=tool_call.id, tool_name=tool_call.function.name, arguments=arguments
    )


def _to_litellm_tool(tool_name: str, tool: Tool) -> dict[str, Any]:
    function = {"name": tool_name, "description": tool.description, "parameters": tool.input_schema}
    return {"type": "function", "function": function}


def _merge_user_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for message in messages:
        if message["role"] == "user" and merged and merged[-1]["role"] == "user":
            merged[-1] = {
                **merged[-1],
                "content": f"{merged[-1]['content']}\n\n{message['content']}",
            }
        else:
            merged.append(message)
    return merged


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
