"""The ConfiguredCompactor."""

import asyncio
import logging
import time
from collections.abc import Mapping

from buckwheat.compaction.base import Compaction
from buckwheat.exceptions import CompactionFailedError, describe_error
from buckwheat.ledger import SpendLedger
from buckwheat.logs import current_turn_fields, milliseconds_since
from buckwheat.memory.base import Memory
from buckwheat.model import Model
from buckwheat.turn import Turn

logger = logging.getLogger(__name__)


class ConfiguredCompactor:
    """Shortens a Session's stored Turns when its Compaction says it is time."""

    def __init__(self, compaction: Compaction, models: Mapping[str, Model], memory: Memory) -> None:
        """Create a ConfiguredCompactor.

        Args:
            compaction: How the Turns are shortened, and when.
            models: The Models, by name.
            memory: Where Sessions are stored.
        """
        self._compaction = compaction
        self._models = models
        self._memory = memory

    async def compact_turns(
        self, session_id: str, model: Model, turns: list[Turn], spend_ledger: SpendLedger
    ) -> list[Turn]:
        """Shorten the stored Turns if the Compaction says it is time.

        Args:
            session_id: The id of the Session.
            model: The Model of the Turn.
            turns: The Session's Turns, oldest first.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            The Turns now stored, oldest first.

        Raises:
            CompactionFailedError: If the Compaction fails; the stored Turns stay as they were.
            asyncio.CancelledError: If cancelled; the stored Turns stay as they were.
        """
        context_tokens = await self._memory.get_context_tokens(session_id)
        started = time.monotonic()
        try:
            if not self._is_due(turns, context_tokens, model):
                return turns
            compacted = await self._compaction.compact(
                turns, model=self._get_model(model), spend_ledger=spend_ledger
            )
            await self._memory.replace_turns(session_id, compacted)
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
            msg = f"Cannot compact history (Caused by {describe_error(error)})"
            raise CompactionFailedError(msg) from error
        logger.info(
            "compaction_finished",
            extra={
                **current_turn_fields(),
                "status": "completed",
                "turns_before": len(turns),
                "turns_after": len(compacted),
                "duration_ms": milliseconds_since(started),
            },
        )
        return compacted

    def _is_due(self, turns: list[Turn], context_tokens: int | None, model: Model) -> bool:
        return self._compaction.should_compact(
            turns, context_tokens=context_tokens, context_window=model.get_context_window()
        )

    def _get_model(self, turn_model: Model) -> Model:
        compaction = self._compaction
        model = turn_model if compaction.model_name is None else self._models[compaction.model_name]
        return model.with_params(compaction.model_params)
