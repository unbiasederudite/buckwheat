"""The functions that convert Messages between the package and LangChain."""

from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.messages.tool import ToolCall

from buckwheat.message import Message, MessagePart, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import ModelCall, Spend


def to_langchain_reply(message: Message, call: ModelCall) -> AIMessage:
    """Convert the reply of a model call to a LangChain AI message that keeps its id.

    Args:
        message: The Message; its tool call parts become the tool calls.
        call: The model call that wrote the Message; its tokens become the
            `usage_metadata` of the AI message and its model id the `model_name` in the
            `response_metadata`.

    Returns:
        The AI message, with the text of the Message.
    """
    return AIMessage(
        content=message.text,
        tool_calls=_to_langchain_tool_calls(message),
        id=message.id,
        usage_metadata=_to_usage_metadata(call.spend),
        response_metadata={"model_name": call.model_id},
    )


def to_langchain_messages(message: Message) -> list[AnyMessage]:
    """Convert a Message to LangChain messages that keep its id.

    Args:
        message: The Message.

    Returns:
        One message with the id of the Message, or one for each tool result of a `tool` Message;
        the first of those has the id of the Message, the others get `<id>:<number>`.
    """
    if message.role == "tool":
        results = [part for part in message.parts if part.type == "tool_result"]
        return [
            ToolMessage(
                content=result.text,
                tool_call_id=result.tool_call_id,
                status="error" if result.is_error else "success",
                id=message.id if number == 0 else f"{message.id}:{number}",
            )
            for number, result in enumerate(results)
        ]
    if message.role == "assistant":
        return [
            AIMessage(
                content=message.text, tool_calls=_to_langchain_tool_calls(message), id=message.id
            )
        ]
    return [HumanMessage(content=message.text, id=message.id)]


def from_langchain_message(message: BaseMessage) -> Message:
    """Convert a LangChain message to a Message.

    Args:
        message: The LangChain message; one that is neither an AI nor a tool message is a user one.

    Returns:
        The Message, with the id of the message; a new id if the message has none.
    """
    # A graph whose state doesn't add ids can return a message without one.
    message_id = message.id or uuid4().hex
    if isinstance(message, ToolMessage):
        result = ToolResultPart(
            tool_call_id=message.tool_call_id,
            text=message.text,
            is_error=message.status == "error",
        )
        return Message(id=message_id, role="tool", parts=[result])
    if not isinstance(message, AIMessage):
        return Message(id=message_id, role="user", parts=[TextPart(text=message.text)])
    tool_calls: list[MessagePart] = [
        ToolCallPart(
            tool_call_id=tool_call["id"] or "",
            tool_name=tool_call["name"],
            arguments=tool_call["args"],
        )
        for tool_call in message.tool_calls
    ]
    parts: list[MessagePart] = (
        [TextPart(text=message.text)] if message.text or not tool_calls else []
    )
    return Message(id=message_id, role="assistant", parts=[*parts, *tool_calls])


def _to_usage_metadata(spend: Spend) -> UsageMetadata:
    output_tokens = spend.output_tokens + spend.reasoning_tokens  # LangChain counts both
    return UsageMetadata(
        input_tokens=spend.input_tokens,
        output_tokens=output_tokens,
        total_tokens=spend.input_tokens + output_tokens,
        input_token_details={
            "cache_read": spend.cache_read_tokens,
            "cache_creation": spend.cache_write_tokens,
        },
        output_token_details={"reasoning": spend.reasoning_tokens},
    )


def _to_langchain_tool_calls(message: Message) -> list[ToolCall]:
    return [
        ToolCall(name=part.tool_name, args=part.arguments, id=part.tool_call_id, type="tool_call")
        for part in message.parts
        if part.type == "tool_call"
    ]
