"""The function that builds a LiteLLM request from a CompletionRequest."""

from typing import Any

from pydantic_core import to_json

from buckwheat.message import Message
from buckwheat.model.completion_request import CompletionRequest
from buckwheat.model.tool_definition import ToolDefinition


def build_litellm_request(request: CompletionRequest) -> dict[str, Any]:
    """Build the LiteLLM request for a CompletionRequest.

    Args:
        request: What the Model is asked.

    Returns:
        The arguments of the LiteLLM call.
    """
    litellm_messages = [{"role": "system", "content": request.instructions}]
    for message in request.messages:
        litellm_messages.extend(_to_litellm_messages(message))
    # Some providers refuse two messages of one role in a row.
    litellm_messages = _merge_consecutive_messages(litellm_messages)
    # The request's own arguments come last: the parameters cannot replace them.
    litellm_request: dict[str, Any] = {
        **request.model.litellm_params,
        "model": request.model.litellm_id,
        "messages": litellm_messages,
    }
    if request.tools:
        litellm_request["tools"] = [_to_litellm_tool(tool) for tool in request.tools.values()]
        # Without this LiteLLM imports its MCP gateway, which needs the `mcp` package.
        litellm_request["_skip_mcp_handler"] = True
    return litellm_request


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
        # Not "": LiteLLM would put a placeholder text in its place for some providers.
        litellm_message["content"] = message.text or None
    return [litellm_message]


def _merge_consecutive_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        # Tool results stay apart: each one answers its own call.
        if role in ("user", "assistant") and merged and merged[-1]["role"] == role:
            merged[-1] = _join_messages(merged[-1], message)
        else:
            merged.append(message)
    return merged


def _join_messages(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    content = "\n\n".join(text for text in (first["content"], second["content"]) if text)
    joined = {**first, "content": content}
    tool_calls = [*first.get("tool_calls", []), *second.get("tool_calls", [])]
    if tool_calls:
        joined["tool_calls"] = tool_calls
        joined["content"] = content or None
    return joined


def _to_litellm_tool(tool: ToolDefinition) -> dict[str, Any]:
    function = {"name": tool.name, "description": tool.description, "parameters": tool.input_schema}
    return {"type": "function", "function": function}
