"""The base of Compactor plugins."""

from abc import abstractmethod
from typing import Any

from pydantic import Field

from buckwheat.conversation import Conversation
from buckwheat.model import CompletionRunner, Model
from buckwheat.plugin import Plugin


class Compactor(Plugin):
    """How a Session's Conversation is shortened, and when."""

    model: Model | None = None
    """The Model the Compactor calls; the Turn's Model if not set."""

    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for the Compactor's model calls, such as `temperature`; none if not set."""

    @abstractmethod
    def should_compact(self, conversation: Conversation, *, context_window: int | None) -> bool:
        """Decide whether to compact the Session's Conversation.

        Args:
            conversation: What the Session holds; its `context_size` is None if unknown.
            context_window: The most input tokens the Turn's Model accepts; None if unknown.

        Returns:
            True to compact.

        Raises:
            ValueError: If a needed context window is unknown.
        """

    @abstractmethod
    async def compact(
        self, conversation: Conversation, *, completion_runner: CompletionRunner, model: Model
    ) -> Conversation:
        """Shorten the Conversation, such as by replacing older Turns with a Compaction.

        Args:
            conversation: What the Session holds.
            completion_runner: What calls a Model and records each call.
            model: The Model to call.

        Returns:
            The new Conversation, whose spend is at least that of the given one.

        Raises:
            ModelFailedError: If a Model's response cannot be used.
        """
