"""The CompactionRunner, what shortens a Session's stored Conversation."""

import asyncio
import logging
import time

from buckwheat.conversation import Conversation
from buckwheat.exceptions import CompactorFailedError
from buckwheat.logs import get_log_fields, milliseconds_since
from buckwheat.session.compaction_request import CompactionRequest
from buckwheat.session.stored_session import StoredSession
from buckwheat.tracing import start_as_current_span

logger = logging.getLogger(__name__)


class CompactionRunner:
    """What shortens a Session's stored Conversation when its Compactor says it is time."""

    def __init__(self, stored_session: StoredSession) -> None:
        """Create a CompactionRunner.

        Args:
            stored_session: The StoredSession of the Session.
        """
        self._stored_session = stored_session

    async def compact(self, request: CompactionRequest) -> Conversation:
        """Shorten the stored Conversation if the Compactor says it is time.

        Args:
            request: What to compact.

        Returns:
            The Conversation now stored.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the SessionStore.
            CompactorFailedError: If the Compactor fails; the stored Conversation stays as it was.
            asyncio.CancelledError: If cancelled; the stored Conversation stays as it was.
            Exception: Other errors of the SessionStore pass through unchanged.
        """
        started = time.monotonic()
        conversation = request.conversation
        try:
            if not self._is_due(request):
                return conversation
        except Exception as error:
            logger.warning(
                "compaction_finished",
                extra={
                    **get_log_fields(),
                    "status": "failed",
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            raise
        with start_as_current_span("compaction", {}) as span:
            try:
                shortened = await self._shorten(request)
                await self._stored_session.set_conversation(shortened)
            except asyncio.CancelledError:
                logger.info(
                    "compaction_finished",
                    extra={
                        **get_log_fields(),
                        "status": "cancelled",
                        "duration_ms": milliseconds_since(started),
                    },
                )
                raise
            except Exception as error:
                logger.warning(
                    "compaction_finished",
                    extra={
                        **get_log_fields(),
                        "status": "failed",
                        "duration_ms": milliseconds_since(started),
                    },
                    exc_info=error,
                )
                raise
            span.set_attribute("buckwheat.compaction.turns_before", len(conversation.turns))
            span.set_attribute("buckwheat.compaction.turns_after", len(shortened.turns))
            logger.info(
                "compaction_finished",
                extra={
                    **get_log_fields(),
                    "status": "completed",
                    "turns_before": len(conversation.turns),
                    "turns_after": len(shortened.turns),
                    "duration_ms": milliseconds_since(started),
                },
            )
        return shortened

    def _is_due(self, request: CompactionRequest) -> bool:
        try:
            return request.compactor.should_compact(
                request.conversation,
                context_window=request.turn_model.get_context_window(),
            )
        except Exception as error:
            msg = "Cannot compact conversation"
            raise CompactorFailedError(msg) from error

    async def _shorten(self, request: CompactionRequest) -> Conversation:
        try:
            return await request.compactor.compact(
                request.conversation,
                completion_runner=request.completion_runner,
                model=request.effective_model.with_params(request.compactor.model_params),
            )
        except Exception as error:
            msg = "Cannot compact conversation"
            raise CompactorFailedError(msg) from error
