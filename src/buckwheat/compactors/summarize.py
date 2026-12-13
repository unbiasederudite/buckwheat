"""The `summarize` Compactor plugin."""

from typing import override

from pydantic import Field
from pydantic_core import to_json

from buckwheat.compactors.base import Compactor
from buckwheat.conversation import Compaction, Conversation
from buckwheat.exceptions import ConfigError
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from buckwheat.turn import Turn

_ASK_FOR_SUMMARY = "Write the summary of the conversation above."


@Compactor.registry.register("summarize")
class SummarizeCompactor(Compactor):
    """A Compactor that replaces the oldest Turns with a summary."""

    instructions: str
    """What the Model is told to do when it writes the summary."""

    threshold: float = Field(gt=0, le=1, strict=True, allow_inf_nan=False)
    """The filled share of the context window at which compaction starts."""

    keep_recent_turns: int = Field(gt=0, strict=True)
    """The number of latest completed Turns to keep unchanged."""

    @override
    def should_compact(self, conversation: Conversation, *, context_window: int | None) -> bool:
        if context_window is None:
            msg = "Missing 'context_window': unknown for the Turn's Model"
            raise ConfigError(msg)
        context_size = conversation.context_size
        if context_size is None or context_size < self.threshold * context_window:
            return False
        return len(_completed_indexes(conversation.turns)) > self.keep_recent_turns

    @override
    async def _compact(
        self, conversation: Conversation, *, completion_runner: CompletionRunner, model: Model
    ) -> Conversation:
        cut = _completed_indexes(conversation.turns)[-self.keep_recent_turns]
        replaced = Conversation(compaction=conversation.compaction, turns=conversation.turns[:cut])
        transcript = Message(role="user", parts=[TextPart(text=_transcript(replaced.context))])
        completion = await completion_runner.arun(
            CompletionRequest(model, self.instructions, [transcript])
        )
        text = f"<conversation_summary>\n{completion.message.text}\n</conversation_summary>"
        summary = Message(role="user", parts=[TextPart(text=text)])
        compaction = Compaction(summary=summary, spend=replaced.spend)
        return Conversation(compaction=compaction, turns=conversation.turns[cut:])


def _completed_indexes(turns: list[Turn]) -> list[int]:
    return [index for index, turn in enumerate(turns) if not turn.is_failed]


def _transcript(messages: list[Message]) -> str:
    lines = "\n".join(line for message in messages for line in _lines(message))
    return f"<conversation>\n{lines}\n</conversation>\n\n{_ASK_FOR_SUMMARY}"


def _lines(message: Message) -> list[str]:
    lines = []
    for part in message.parts:
        if isinstance(part, TextPart):
            lines.append(f"{message.role}: {part.text}")
        elif isinstance(part, ToolCallPart):
            arguments = to_json(part.arguments).decode()
            lines.append(
                f"{message.role} called {part.tool_name}({arguments}) [{part.tool_call_id}]"
            )
        elif isinstance(part, ToolResultPart):
            kind = "error" if part.is_error else "result"
            lines.append(f"tool {kind} [{part.tool_call_id}]: {part.text}")
    return lines
