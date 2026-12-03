"""The `summarize` Compaction plugin."""

from typing import override

from pydantic import Field
from pydantic_core import to_json

from buckwheat.compaction.base import Compaction
from buckwheat.exceptions import ConfigError
from buckwheat.ledger import SpendLedger
from buckwheat.messages import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import Model
from buckwheat.spend import Spend
from buckwheat.turn import Turn, completed_messages

_ASK_FOR_SUMMARY = "Write the summary of the conversation above."


@Compaction.register_plugin("summarize")
class SummarizeCompaction(Compaction):
    """A Compaction that replaces the oldest Turns with a summary."""

    model_name: str
    """The name of the Model that writes the summary."""

    instructions: str
    """What the Model is told to do when it writes the summary."""

    threshold: float = Field(gt=0, le=1, strict=True, allow_inf_nan=False)
    """The filled share of the context window at which compaction starts."""

    keep_recent_turns: int = Field(gt=0, strict=True)
    """The number of latest completed Turns to keep unchanged."""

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
