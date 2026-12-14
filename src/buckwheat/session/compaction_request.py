"""The CompactionRequest, what one compaction works on."""

from dataclasses import dataclass

from buckwheat.compactors.base import Compactor
from buckwheat.conversation import Conversation
from buckwheat.model import CompletionRunner, Model


@dataclass(frozen=True)
class CompactionRequest:
    """What one compaction works on."""

    conversation: Conversation
    """The Conversation to compact."""

    compactor: Compactor
    """The Compactor that decides whether to compact, and compacts."""

    completion_runner: CompletionRunner
    """The CompletionRunner that calls the Model and records each call."""

    turn_model: Model
    """The Turn's Model."""

    @property
    def effective_model(self) -> Model:
        """The Model the Compactor calls: its own, or the Turn's."""
        return self.turn_model if self.compactor.model is None else self.compactor.model
