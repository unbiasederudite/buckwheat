"""A custom Agent that runs the tool loop itself, written with only the public imports."""

from collections.abc import Mapping
from typing import override

from buckwheat import (
    Agent,
    CompletionRequest,
    CompletionRunner,
    Message,
    MessagePart,
    Model,
    Tool,
    ToolCallPart,
    ToolFailedError,
    ToolResultPart,
)


class ToolLoopAgent(Agent):
    """An Agent that calls the Model and runs the Tools it asks for, until it answers."""

    @override
    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        added: list[Message] = []
        while True:
            completion = await completion_runner.arun(
                CompletionRequest(model, self.instructions, messages + added, tools)
            )
            reply = completion.message
            added.append(reply)
            calls = [part for part in reply.parts if isinstance(part, ToolCallPart)]
            if not calls:
                return added
            results: list[MessagePart] = []
            for call in calls:
                results.append(await self._run_tool(call, tools))
            added.append(Message(role="tool", parts=results))

    async def _run_tool(self, call: ToolCallPart, tools: Mapping[str, Tool]) -> ToolResultPart:
        # The model reads an error as the call's result, and can try again or answer.
        if call.tool_name not in tools:
            text, is_error = f"Unknown tool {call.tool_name!r}", True
        else:
            try:
                text, is_error = (
                    await tools[call.tool_name].call(call.arguments),
                    False,
                )
            except ToolFailedError as error:
                text, is_error = str(error), True
        return ToolResultPart(tool_call_id=call.tool_call_id, text=text, is_error=is_error)
