"""The functions that read a LiteLLM response."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic import ValidationError

from buckwheat.exceptions import ModelFailedError
from buckwheat.message import MessagePart, TextPart, ToolCallPart
from buckwheat.model.spend import Spend

# The finish reasons (OpenAI's, as LiteLLM maps them) after which a response is not a usable answer.
_UNFINISHED_REASONS = {
    "length": "cut off by the token limit",
    "content_filter": "withheld by the provider",
}


@contextmanager
def _raising_model_failed() -> Iterator[None]:
    # A response of an unexpected shape fails like any other unusable response.
    try:
        yield
    except ModelFailedError:
        raise
    except Exception as error:
        msg = "Cannot read response"
        raise ModelFailedError(msg) from error


@_raising_model_failed()
def read_responded_litellm_id(response: Any) -> str | None:
    """Read the id of the model that responded, as LiteLLM names it.

    Args:
        response: The LiteLLM response.

    Returns:
        The LiteLLM id, which may have a provider in front; None if the response names none.

    Raises:
        ModelFailedError: If the response cannot be read.
    """
    return str(response.model) if response.model else None


@_raising_model_failed()
def read_spend(response: Any) -> Spend:
    """Read the tokens and cost of a call.

    Args:
        response: The LiteLLM response.

    Returns:
        The Spend of the call.

    Raises:
        ModelFailedError: If the response cannot be read.
    """
    output_tokens, reasoning_tokens = _split_completion_tokens(response.usage)
    cache_read_tokens, cache_write_tokens = _read_cache_tokens(response.usage)
    return Spend(
        input_tokens=response.usage.prompt_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        cost_usd=_read_cost_usd(response),
    )


@_raising_model_failed()
def read_finish_reason(response: Any) -> str | None:
    """Read why the model stopped.

    Args:
        response: The LiteLLM response.

    Returns:
        The finish reason, or None if the response has none.

    Raises:
        ModelFailedError: If the response cannot be read.
    """
    finish_reason: str | None = response.choices[0].finish_reason
    return finish_reason


@_raising_model_failed()
def read_message_parts(response: Any) -> list[MessagePart]:
    """Read the response as the parts of a Message.

    Args:
        response: The LiteLLM response.

    Returns:
        The parts: the text, if any, then the tool calls.

    Raises:
        ModelFailedError: If the response is cut off, withheld, empty or cannot be read, or the
            arguments of a tool call are not a JSON object.
    """
    choice = response.choices[0]
    problem = _UNFINISHED_REASONS.get(choice.finish_reason)
    if problem is not None:
        msg = f"Cannot read response: {problem}"
        raise ModelFailedError(msg)
    litellm_message = choice.message
    parts: list[MessagePart] = (
        [TextPart(text=litellm_message.content)] if litellm_message.content else []
    )
    parts.extend(_to_tool_call_part(tool_call) for tool_call in litellm_message.tool_calls or [])
    if not parts:
        msg = "Cannot read response: no text"
        raise ModelFailedError(msg)
    return parts


def _split_completion_tokens(usage: Any) -> tuple[int, int]:
    completion_tokens_details = usage.completion_tokens_details
    reasoning_tokens = _to_token_count(
        None if completion_tokens_details is None else completion_tokens_details.reasoning_tokens
    )
    completion_tokens = usage.completion_tokens
    # More reasoning than completion tokens means the provider counts them apart already.
    if reasoning_tokens > completion_tokens:
        return completion_tokens, reasoning_tokens
    return completion_tokens - reasoning_tokens, reasoning_tokens


def _read_cache_tokens(usage: Any) -> tuple[int, int]:
    prompt_tokens_details = usage.prompt_tokens_details
    if prompt_tokens_details is None:
        return 0, 0
    # LiteLLM deletes cache_write_tokens from the object when the provider gives no number.
    cache_write_tokens = getattr(prompt_tokens_details, "cache_write_tokens", None)
    return _to_token_count(prompt_tokens_details.cached_tokens), _to_token_count(cache_write_tokens)


def _to_token_count(tokens: Any) -> int:
    return tokens if isinstance(tokens, int) and tokens > 0 else 0


def _read_cost_usd(response: Any) -> float | None:
    # The cost is unknown if LiteLLM gives None or anything that Spend does not accept as a cost.
    try:
        return Spend(cost_usd=response.hidden_params.get("response_cost")).cost_usd
    except ValidationError:
        return None


def _to_tool_call_part(tool_call: Any) -> ToolCallPart:
    arguments_json = tool_call.function.arguments
    try:
        # A tool without parameters can come with an empty string instead of "{}".
        arguments = json.loads("{}" if arguments_json == "" else arguments_json)
    except json.JSONDecodeError:
        arguments = None
    if not isinstance(arguments, dict):
        msg = "Cannot read response: the arguments of a tool call are not a JSON object"
        raise ModelFailedError(msg)
    return ToolCallPart(
        tool_call_id=tool_call.id, tool_name=tool_call.function.name, arguments=arguments
    )
