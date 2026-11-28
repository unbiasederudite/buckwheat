"""The contract every Compaction plugin fulfils."""

from abc import abstractmethod
from typing import Any, ClassVar

from pydantic import Field

from agent.ledger import SpendLedger
from agent.model import Model
from agent.plugin import Plugin
from agent.turn import Turn


class Compaction(Plugin):
    """How a Session's Turns are replaced by fewer ones, and when.

    Attributes:
        model_name: Name of the Model the plugin calls; plugins that call none ignore it, and
            those that need one redeclare it as required.
        model_params: Extra arguments for the Model's calls; they win over the Model's own.
    """

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "agent.compaction"

    model_name: str | None = None
    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)

    @abstractmethod
    def should_compact(
        self, turns: list[Turn], *, context_tokens: int | None, context_window: int | None
    ) -> bool:
        """Decide whether to replace the Session's Turns before the next Turn runs.

        Args:
            turns: All the Session's Turns, oldest first.
            context_tokens: The tokens the context had after the last completed Turn; None if
                unknown.
            context_window: The context window of the Model of the Turn about to run; None if
                unknown.

        Returns:
            True if `compact` is to run before the next Turn.

        Raises:
            ConfigError: If the plugin needs the window and it is unknown.
        """

    @abstractmethod
    async def compact(
        self,
        turns: list[Turn],
        *,
        model: Model,
        spend_ledger: SpendLedger,
    ) -> list[Turn]:
        """Replace the Session's Turns; called only after `should_compact` said yes.

        Args:
            turns: All the Session's Turns, oldest first.
            model: The Model named by `model_name`; the Turn's own Model if that is unset.
            spend_ledger: Where the tokens and cost of any model call are recorded.

        Returns:
            The Turns the Session keeps from now on, oldest first; together they carry at least
            the spend of all the Turns, so that the Session's usage and cost do not shrink.

        Raises:
            ModelFailedError: If a Model's reply cannot be used.
        """
