"""The base of Compactor plugins."""

from abc import abstractmethod
from typing import Any, ClassVar, final

from pydantic import Field

from buckwheat.conversation import Conversation
from buckwheat.ledger import SpendLedger
from buckwheat.model import Model
from buckwheat.plugin import Plugin
from buckwheat.registry import PluginRegistry


class Compactor(Plugin, package_name="buckwheat.compactors"):
    """How a Session's Conversation is shortened, and when."""

    registry: ClassVar[PluginRegistry["Compactor"]]

    model: Model | None = None
    """The Model the Compactor calls; the Turn's Model if not set."""

    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for the Compactor's model calls, such as `temperature`."""

    @abstractmethod
    def should_compact(
        self, conversation: Conversation, *, context_size: int | None, context_window: int | None
    ) -> bool:
        """Decide whether to compact the Session's Conversation.

        Args:
            conversation: What the Session holds.
            context_size: The size of the context in tokens; None if unknown.
            context_window: The most input tokens the Turn's Model accepts; None if unknown.

        Returns:
            True to compact.

        Raises:
            ConfigError: If a needed context window is unknown.
        """

    @final
    async def compact(
        self, conversation: Conversation, *, model: Model, spend_ledger: SpendLedger
    ) -> Conversation:
        """Shorten the Conversation, such as by replacing older Turns with a Compaction.

        Args:
            conversation: What the Session holds.
            model: The Model to call; the Compactor's `model_params` are added to it.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            The new Conversation, whose spend is at least that of the given one.

        Raises:
            ModelFailedError: If a Model's reply cannot be used.
        """
        return await self._compact(
            conversation, model=model.with_params(self.model_params), spend_ledger=spend_ledger
        )

    @abstractmethod
    async def _compact(
        self, conversation: Conversation, *, model: Model, spend_ledger: SpendLedger
    ) -> Conversation:
        """Shorten the Conversation.

        Args:
            conversation: What the Session holds.
            model: The Model to call.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            The new Conversation, whose spend is at least that of the given one.

        Raises:
            ModelFailedError: If a Model's reply cannot be used.
        """
