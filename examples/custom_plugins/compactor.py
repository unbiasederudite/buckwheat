"""A custom Compactor that keeps only the last Turn."""

from typing import override

from buckwheat import Compaction, Compactor, CompletionRunner, Conversation, Model


class KeepLastTurn(Compactor):
    """A Compactor that keeps only the last Turn, and the spend of the dropped Turns."""

    @override
    def should_compact(self, conversation: Conversation, *, context_window: int | None) -> bool:
        return len(conversation.turns) > 1

    @override
    async def compact(
        self,
        conversation: Conversation,
        *,
        completion_runner: CompletionRunner,
        model: Model,
    ) -> Conversation:
        dropped = Conversation(compaction=conversation.compaction, turns=conversation.turns[:-1])
        return Conversation(
            compaction=Compaction(spend=dropped.spend), turns=conversation.turns[-1:]
        )
