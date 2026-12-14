"""The Conversation of a Session and the Compaction inside it."""

from pydantic import Field

from buckwheat.message import Message
from buckwheat.model.spend import Spend
from buckwheat.strict import StrictModel
from buckwheat.turn import Turn


class Compaction(StrictModel):
    """The compacted past of a Session: what stands in for the Turns a Compactor replaced."""

    summary: Message | None = None
    """The Message that stands in for the replaced Turns; None if nothing stands in for them."""

    spend: Spend = Field(default_factory=Spend)
    """The Spend of the replaced Turns, not of compacting them."""


class Conversation(StrictModel):
    """What a Session holds: any compacted past, then the Turns not covered by it."""

    compaction: Compaction | None = None
    """The compacted past; None if nothing was compacted."""

    turns: list[Turn] = Field(default_factory=list)
    """The Turns, oldest first, failed ones included."""

    @property
    def messages(self) -> list[Message]:
        """What was said: the Messages of each completed Turn."""
        messages: list[Message] = []
        for turn in self.turns:
            if not turn.is_failed:
                messages.append(turn.user_message)
                messages.extend(turn.response_messages)
        return messages

    @property
    def context(self) -> list[Message]:
        """What the model reads as the past: the summary, if any, then the messages."""
        if self.compaction is None or self.compaction.summary is None:
            return self.messages
        return [self.compaction.summary, *self.messages]

    @property
    def context_size(self) -> int | None:
        """The context size in tokens, from the newest Turn that has one; None if no Turn has."""
        for turn in reversed(self.turns):
            if (input_tokens := turn.context_input_tokens) is not None:
                return input_tokens + turn.context_output_tokens
        return None

    @property
    def spend(self) -> Spend:
        """The tokens and cost of the whole Session, including that of compacted Turns."""
        replaced = Spend() if self.compaction is None else self.compaction.spend
        return sum((turn.spend for turn in self.turns), replaced)
