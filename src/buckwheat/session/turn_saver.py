"""The TurnSaver, what stores a Turn of a Session."""

import asyncio
import logging
import time

from buckwheat.logs import get_log_fields, milliseconds_since
from buckwheat.session.stored_session import StoredSession
from buckwheat.turn import Turn

logger = logging.getLogger(__name__)


class TurnSaver:
    """What stores a Turn of a Session and logs it."""

    def __init__(self, stored_session: StoredSession) -> None:
        """Create a TurnSaver.

        Args:
            stored_session: The StoredSession of the Session.
        """
        self._stored_session = stored_session

    async def save(self, turn: Turn) -> None:
        """Store a Turn that ran.

        Args:
            turn: The Turn to store.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the SessionStore.
            asyncio.CancelledError: If cancelled while storing.
            Exception: Other errors of the SessionStore pass through unchanged.
        """
        started = time.monotonic()
        try:
            await self._stored_session.add_turn(turn)
        except asyncio.CancelledError:
            logger.info(
                "turn_save_finished",
                extra={
                    **get_log_fields(),
                    "status": "cancelled",
                    "duration_ms": milliseconds_since(started),
                },
            )
            raise
        except Exception as error:
            logger.warning(
                "turn_save_finished",
                extra={
                    **get_log_fields(),
                    "status": "failed",
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            raise
        logger.debug(
            "turn_save_finished",
            extra={
                **get_log_fields(),
                "status": "completed",
                "duration_ms": milliseconds_since(started),
            },
        )
