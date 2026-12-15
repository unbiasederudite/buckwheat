"""The function that runs a compiled graph on the Messages of a Turn."""

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import MessagesState
from langgraph.graph.state import CompiledStateGraph

from buckwheat.agents.langchain_adapter.langchain_messages import (
    from_langchain_message,
    to_langchain_messages,
)
from buckwheat.agents.langchain_adapter.turn_completion_context import (
    TurnCompletionContext,
    bind_turn_completion_context,
)
from buckwheat.exceptions import AgentError, AgentFailedError
from buckwheat.message import Message
from buckwheat.model import CompletionRunner


async def run_graph(
    graph: CompiledStateGraph[Any],
    messages: list[Message],
    completion_runner: CompletionRunner,
    instructions: str,
) -> list[Message]:
    """Run a compiled graph on the Messages of a Turn and read what it added.

    Args:
        graph: The compiled graph; its state has a `messages` list.
        messages: The Messages to reply to, oldest first.
        completion_runner: What calls a Model and records each call.
        instructions: The instructions added to every call.

    Returns:
        The AI and tool messages that the graph added, as Messages.

    Raises:
        AgentFailedError: If the graph fails, returns no `messages` list, or adds no AI message.
        AgentError: Any AgentError that the run raises passes through unchanged.
    """
    input_messages = [
        langchain_message
        for message in messages
        for langchain_message in to_langchain_messages(message)
    ]
    input_ids = {message.id for message in input_messages}
    try:
        with bind_turn_completion_context(TurnCompletionContext(completion_runner, instructions)):
            state = await graph.ainvoke(MessagesState(messages=input_messages))
    except AgentError:
        raise
    except Exception as error:
        msg = "Cannot run graph"
        raise AgentFailedError(msg) from error
    if "messages" not in state:
        msg = "Cannot run graph: its output has no 'messages' list"
        raise AgentFailedError(msg)
    response_messages = [
        message
        for message in state["messages"]
        if message.id not in input_ids and isinstance(message, AIMessage | ToolMessage)
    ]
    if not any(isinstance(message, AIMessage) for message in response_messages):
        msg = "Cannot run graph: it added no AI message"
        raise AgentFailedError(msg)
    return [from_langchain_message(message) for message in response_messages]
