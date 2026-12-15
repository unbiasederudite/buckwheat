"""A custom Compactor that keeps only the last Turn."""

# Use it: give `compactor=KeepLastTurn()` to an Agent.

from typing import override

from buckwheat import Compaction, Compactor, CompletionRunner, Conversation, Model


class KeepLastTurn(Compactor):
    """A Compactor that keeps only the last Turn, and the spend of the dropped Turns."""

    @override
    def should_compact(self, conversation: Conversation, *, context_window: int | None) -> bool:
        # Asked before a Turn runs; True means `compact` is called.
        return len(conversation.turns) > 1

    @override
    async def compact(
        self,
        conversation: Conversation,
        *,
        completion_runner: CompletionRunner,
        model: Model,
    ) -> Conversation:
        # A real Compactor would summarize with `completion_runner`; this one just drops.
        # The dropped Turns' spend is kept, so the Session's total stays right.
        dropped = Conversation(compaction=conversation.compaction, turns=conversation.turns[:-1])
        return Conversation(
            compaction=Compaction(spend=dropped.spend), turns=conversation.turns[-1:]
        )
