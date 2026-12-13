"""The CompactionRequest."""

from dataclasses import dataclass

from buckwheat.compactors.base import Compactor
from buckwheat.conversation import Conversation
from buckwheat.model import CompletionRunner, Model


@dataclass(frozen=True)
class CompactionRequest:
    """What one compaction works on."""

    conversation: Conversation
    """What the Session holds."""

    compactor: Compactor
    """How the Conversation is shortened, and when."""

    completion_runner: CompletionRunner
    """What calls a Model and records each call."""

    turn_model: Model
    """The Model of the Turn."""

    @property
    def effective_model(self) -> Model:
        """The Model the Compactor calls: its own, or the Turn's."""
        return self.turn_model if self.compactor.model is None else self.compactor.model
