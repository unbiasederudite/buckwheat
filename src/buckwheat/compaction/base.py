"""The base of Compaction plugins."""

from abc import abstractmethod
from typing import Any, ClassVar

from pydantic import Field

from buckwheat.ledger import SpendLedger
from buckwheat.model import Model
from buckwheat.plugin import Plugin
from buckwheat.turn import Turn


class Compaction(Plugin):
    """How a Session's Turns are replaced with fewer ones, and when."""

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "buckwheat.compaction"

    model_name: str | None = None
    """The name of the Model the Compaction calls; the Turn's Model if not set."""

    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for the Compaction's model calls, such as `temperature`."""

    @abstractmethod
    def should_compact(
        self, turns: list[Turn], *, context_tokens: int | None, context_window: int | None
    ) -> bool:
        """Decide whether to replace the Session's Turns.

        Args:
            turns: The Session's Turns, oldest first.
            context_tokens: The size of the context in tokens; None if unknown.
            context_window: The most input tokens the Turn's Model accepts; None if unknown.

        Returns:
            True to replace the Turns.

        Raises:
            ConfigError: If a needed context window is unknown.
        """

    @abstractmethod
    async def compact(
        self,
        turns: list[Turn],
        *,
        model: Model,
        spend_ledger: SpendLedger,
    ) -> list[Turn]:
        """Replace the Session's Turns with fewer ones.

        Args:
            turns: The Session's Turns, oldest first.
            model: The Model to call.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            All the Turns to keep, oldest first, carrying at least the spend of the given Turns.

        Raises:
            ModelFailedError: If a Model's reply cannot be used.
        """
