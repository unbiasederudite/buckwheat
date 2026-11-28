"""A Compaction that asks a Model to summarize the conversation."""

from typing import override

from pydantic import Field
from pydantic_core import to_json

from agent.compaction.base import Compaction
from agent.exceptions import ConfigError
from agent.ledger import SpendLedger
from agent.messages import Message, TextPart, ToolCallPart, ToolResultPart
from agent.model import Model
from agent.spend import Spend
from agent.turn import Turn, completed_messages

_ASK_FOR_SUMMARY = "Write the summary of the conversation above."


@Compaction.register_plugin("summarize")
class SummarizeCompaction(Compaction):
    """A Compaction that has a Model summarize the oldest Turns when the history grows long.

    Attributes:
        model_name: Name of the Model that writes the summary.
        instructions: What the Model is told to do; no default, since the wording decides what the
            summary keeps.
        threshold: Fraction of the Turn's Model context window, reached by the context after the
            last completed Turn, at which the history is summarized.
        keep_recent_turns: How many of the latest completed Turns stay as they are.
    """

    model_name: str
    instructions: str
    threshold: float = Field(gt=0, le=1, strict=True)
    keep_recent_turns: int = Field(ge=1, strict=True)

    @override
    def should_compact(
        self, turns: list[Turn], *, context_tokens: int | None, context_window: int | None
    ) -> bool:
        if context_window is None:
            msg = "Missing 'context_window': unknown for the Turn's Model"
            raise ConfigError(msg)
        if context_tokens is None or context_tokens < self.threshold * context_window:
            return False
        return len(_completed_indexes(turns)) > self.keep_recent_turns

    @override
    async def compact(
        self,
        turns: list[Turn],
        *,
        model: Model,
        spend_ledger: SpendLedger,
    ) -> list[Turn]:
        cut = _completed_indexes(turns)[-self.keep_recent_turns]
        replaced, kept = turns[:cut], turns[cut:]
        transcript = Message(
            role="user", parts=[TextPart(text=_transcript(completed_messages(replaced)))]
        )
        reply = await model.acomplete(self.instructions, [transcript], spend_ledger=spend_ledger)
        summary = Turn(
            turn_id=None,
            requested_model_id=model.litellm_model_id,
            user_message=Message(
                role="user",
                parts=[
                    TextPart(text=f"<conversation_summary>\n{reply.text}\n</conversation_summary>")
                ],
            ),
            response_messages=[],
            spend=_total_spend(replaced),
        )
        return [summary, *kept]


def _completed_indexes(turns: list[Turn]) -> list[int]:
    return [index for index, turn in enumerate(turns) if turn.error_message is None]


def _total_spend(turns: list[Turn]) -> dict[str, Spend]:
    spend_ledger = SpendLedger()
    for turn in turns:
        for answered_model_id, spend in turn.spend.items():
            spend_ledger.record(answered_model_id, spend)
    return spend_ledger.spend


def _transcript(history: list[Message]) -> str:
    lines = "\n".join(line for message in history for line in _lines(message))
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
