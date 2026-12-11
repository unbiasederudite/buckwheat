"""The CompactionRunner and the CompactionRequest it runs."""

import asyncio
import logging
import time
from dataclasses import dataclass

from buckwheat.compactors.base import Compactor
from buckwheat.conversation import Conversation
from buckwheat.exceptions import CompactorFailedError, describe_error
from buckwheat.ledger import SpendLedger
from buckwheat.logs import current_turn_fields, milliseconds_since
from buckwheat.model import Model
from buckwheat.session.stored_session import StoredSession

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompactionRequest:
    """What one compaction works on."""

    compactor: Compactor
    """How the Conversation is shortened, and when."""

    turn_model: Model
    """The Model of the Turn."""

    conversation: Conversation
    """What the Session holds."""

    spend_ledger: SpendLedger
    """Where the tokens and cost are recorded."""

    @property
    def effective_model(self) -> Model:
        """The Model the Compactor calls: its own, or the Turn's."""
        return self.turn_model if self.compactor.model is None else self.compactor.model


class CompactionRunner:
    """What shortens a Session's stored Conversation when its Compactor says it is time."""

    def __init__(self, stored_session: StoredSession) -> None:
        """Create a CompactionRunner.

        Args:
            stored_session: The Session as the store holds it.
        """
        self._stored_session = stored_session

    async def compact(self, request: CompactionRequest) -> Conversation:
        """Shorten the stored Conversation if the Compactor says it is time.

        Args:
            request: What to compact.

        Returns:
            The Conversation now stored.

        Raises:
            CompactorFailedError: If the Compactor fails; the stored Conversation stays as it was.
            asyncio.CancelledError: If cancelled; the stored Conversation stays as it was.
        """
        started = time.monotonic()
        conversation = request.conversation
        try:
            if not request.compactor.should_compact(
                conversation,
                context_size=conversation.context_size,
                context_window=request.turn_model.get_context_window(),
            ):
                return conversation
            shortened = await request.compactor.compact(
                conversation,
                model=request.effective_model,
                spend_ledger=request.spend_ledger,
            )
            await self._stored_session.set_conversation(shortened)
        except asyncio.CancelledError:
            logger.info(
                "compaction_finished",
                extra={
                    **current_turn_fields(),
                    "status": "cancelled",
                    "duration_ms": milliseconds_since(started),
                },
            )
            raise
        except Exception as error:
            logger.warning(
                "compaction_finished",
                extra={
                    **current_turn_fields(),
                    "status": "failed",
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            msg = f"Cannot compact conversation (Caused by {describe_error(error)})"
            raise CompactorFailedError(msg) from error
        logger.info(
            "compaction_finished",
            extra={
                **current_turn_fields(),
                "status": "completed",
                "turns_before": len(conversation.turns),
                "turns_after": len(shortened.turns),
                "duration_ms": milliseconds_since(started),
            },
        )
        return shortened
