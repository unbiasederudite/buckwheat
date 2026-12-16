"""The TurnRunner, what runs one Turn of a Session."""

import asyncio
import logging
import time
from uuid import uuid4

from opentelemetry.util.types import AttributeValue

from buckwheat.conversation import Conversation
from buckwheat.exceptions import TurnFailedError
from buckwheat.logs import bind_turn, get_log_fields, milliseconds_since
from buckwheat.message import Message
from buckwheat.model import CompletionRunner
from buckwheat.model.spend_attributes import get_spend_attributes
from buckwheat.session.compaction_request import CompactionRequest
from buckwheat.session.compaction_runner import CompactionRunner
from buckwheat.session.stored_session import StoredSession
from buckwheat.session.turn_request import TurnRequest
from buckwheat.session.turn_saver import TurnSaver
from buckwheat.tracing import set_span_error, start_as_current_span
from buckwheat.turn import Turn

logger = logging.getLogger(__name__)


class TurnRunner:
    """What runs one Turn of a Session: its compaction, its Agent and its storing."""

    def __init__(self, stored_session: StoredSession) -> None:
        """Create a TurnRunner.

        Args:
            stored_session: The StoredSession of the Session.
        """
        self._stored_session = stored_session
        self._compaction_runner = CompactionRunner(stored_session)
        self._turn_saver = TurnSaver(stored_session)

    async def run(self, request: TurnRequest) -> Turn:
        """Run one Turn and store it.

        Args:
            request: What the Turn is asked.

        Returns:
            The completed Turn.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the SessionStore.
            TurnFailedError: If the Turn fails; a failed save of it does not replace this error.
            asyncio.CancelledError: If cancelled; a Turn with a model call is stored first.
            Exception: Other errors of the SessionStore pass through unchanged.
        """
        turn_id = uuid4().hex
        with bind_turn(turn_id, request.agent.name):
            attributes: dict[str, AttributeValue] = {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": request.agent.name,
                "buckwheat.turn.id": turn_id,
                # Not gen_ai.request.model: one Turn can use several models.
                "buckwheat.requested_litellm_id": request.effective_model.litellm_id,
            }
            if request.effective_tools:
                attributes["buckwheat.offered_tool_names"] = list(request.effective_tools)
            with start_as_current_span(f"invoke_agent {request.agent.name}", attributes) as span:
                started = time.monotonic()
                conversation = await self._stored_session.get_conversation()
                completion_runner = CompletionRunner()
                response_messages: list[Message] = []
                error: BaseException | None = None
                status = "completed"
                try:
                    response_messages = await self._respond(
                        request, conversation, completion_runner
                    )
                except asyncio.CancelledError as caught:
                    error, status = caught, "cancelled"
                except Exception as caught:
                    error, status = caught, "failed"
                turn = Turn(
                    id=turn_id,
                    agent_name=request.agent.name,
                    user_message=request.user_message,
                    response_messages=response_messages,
                    model_calls=completion_runner.model_calls,
                )
                span.set_attributes(get_spend_attributes(turn.spend))
                if error is not None:
                    set_span_error(span, error)
                logger.log(
                    logging.WARNING if status == "failed" else logging.INFO,
                    "turn_finished",
                    extra={
                        **get_log_fields(),
                        "status": status,
                        "requested_litellm_id": request.effective_model.litellm_id,
                        "offered_tool_names": list(request.effective_tools),
                        "duration_ms": milliseconds_since(started),
                        **turn.spend.model_dump(),
                    },
                    exc_info=None if status == "cancelled" else error,
                )
                if turn.model_calls or not turn.is_failed:
                    try:
                        await self._turn_saver.save(turn)
                    except Exception:
                        # A Turn that went well and cannot be saved ends with the save's error. One
                        # that failed or was cancelled ends with its own; the save's is in the log.
                        if error is None:
                            raise
        if isinstance(error, asyncio.CancelledError):
            raise error
        if error is not None:
            msg = "Cannot run turn"
            raise TurnFailedError(msg) from error
        return turn

    async def _respond(
        self,
        request: TurnRequest,
        conversation: Conversation,
        completion_runner: CompletionRunner,
    ) -> list[Message]:
        conversation = await self._compact(request, conversation, completion_runner)
        # The budget starts here: the call of the summary is not counted.
        max_model_calls = request.agent.max_model_calls
        effective_completion_runner = (
            completion_runner
            if max_model_calls is None
            else completion_runner.with_model_call_budget(max_model_calls)
        )
        return await self._run_agent(request, conversation, effective_completion_runner)

    async def _run_agent(
        self,
        request: TurnRequest,
        conversation: Conversation,
        completion_runner: CompletionRunner,
    ) -> list[Message]:
        messages = [*conversation.context, request.user_message]
        model = request.effective_model.with_params(request.effective_model_params)
        return await request.agent.run(completion_runner, model, messages, request.effective_tools)

    async def _compact(
        self,
        request: TurnRequest,
        conversation: Conversation,
        completion_runner: CompletionRunner,
    ) -> Conversation:
        compactor = request.agent.compactor
        if compactor is None:
            return conversation
        return await self._compaction_runner.compact(
            CompactionRequest(conversation, compactor, completion_runner, request.effective_model)
        )
