"""The TurnSaver."""

import asyncio
import logging
import time

from buckwheat.logs import current_turn_fields, milliseconds_since
from buckwheat.session.stored_session import StoredSession
from buckwheat.turn import Turn

logger = logging.getLogger(__name__)


class TurnSaver:
    """What stores the Turns of a Session, also the failed ones, and logs it."""

    def __init__(self, stored_session: StoredSession) -> None:
        """Create a TurnSaver.

        Args:
            stored_session: The Session as the store holds it.
        """
        self._stored_session = stored_session

    async def save(self, turn: Turn) -> None:
        """Store a Turn that ran.

        Args:
            turn: The Turn to store.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the SessionStore.
            asyncio.CancelledError: If cancelled while storing.
        """
        started = time.monotonic()
        try:
            await self._stored_session.add_turn(turn)
        except asyncio.CancelledError:
            logger.info(
                "turn_save_finished",
                extra={
                    **current_turn_fields(),
                    "status": "cancelled",
                    "duration_ms": milliseconds_since(started),
                },
            )
            raise
        except Exception as error:
            logger.warning(
                "turn_save_finished",
                extra={
                    **current_turn_fields(),
                    "status": "failed",
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            raise
        logger.debug(
            "turn_save_finished",
            extra={
                **current_turn_fields(),
                "status": "completed",
                "duration_ms": milliseconds_since(started),
            },
        )
