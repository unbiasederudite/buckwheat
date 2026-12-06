"""The TurnSaver."""

import asyncio
import logging

from buckwheat.logs import current_turn_fields, milliseconds_since
from buckwheat.memory.base import Memory
from buckwheat.turn import Turn

logger = logging.getLogger(__name__)


def _status(error: BaseException | None) -> str:
    if error is None:
        return "completed"
    return "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"


class TurnSaver:
    """Stores a finished Turn in the Memory and logs how it ended."""

    def __init__(self, memory: Memory) -> None:
        """Create a TurnSaver.

        Args:
            memory: Where Sessions are stored.
        """
        self._memory = memory

    async def save(
        self,
        session_id: str,
        turn: Turn,
        *,
        error: BaseException | None,
        started: float,
        context_tokens: int | None,
    ) -> None:
        """Store a Turn, with the context size if the Turn completed.

        Args:
            session_id: The id of the Session.
            turn: The finished Turn.
            error: Why the Turn failed or was cancelled; None if it completed.
            started: When the Turn started, from `time.monotonic()`.
            context_tokens: The size of the context after the Turn; None if unknown.

        Raises:
            ValueError: If `error` and the Turn's `error_message` do not both exist or both not.
            SessionNotFoundError: If the Session no longer exists in the Memory.
            asyncio.CancelledError: If cancelled while saving.
        """
        if (error is None) != (turn.error_message is None):
            msg = "Cannot save turn: its error and its error message do not match"
            raise ValueError(msg)
        outcome = error  # A failed save replaces it: that decides how the Turn ended.
        try:
            # The context size of a failed Turn is not trusted: the earlier one is kept.
            await self._memory.add_turn(
                session_id, turn, context_tokens=context_tokens if error is None else None
            )
        except BaseException as save_error:
            outcome = save_error
            raise
        finally:
            status = _status(outcome)
            logger.log(
                logging.WARNING if status == "failed" else logging.INFO,
                "turn_finished",
                extra={
                    **current_turn_fields(),
                    "status": status,
                    "requested_model_id": turn.requested_model_id,
                    "offered_tool_names": turn.offered_tool_names,
                    "duration_ms": milliseconds_since(started),
                    "input_tokens": turn.usage.input_tokens,
                    "output_tokens": turn.usage.output_tokens,
                    "cost_usd": turn.cost.usd,
                },
                exc_info=outcome,
            )
