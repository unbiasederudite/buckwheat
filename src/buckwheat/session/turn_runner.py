"""The TurnRunner."""

import asyncio
import logging
import time
from uuid import uuid4

from buckwheat.conversation import Conversation
from buckwheat.exceptions import TurnFailedError, describe_error
from buckwheat.logs import bind_turn, current_turn_fields, milliseconds_since
from buckwheat.message import Message
from buckwheat.model import CompletionRunner
from buckwheat.session.compaction_request import CompactionRequest
from buckwheat.session.compaction_runner import CompactionRunner
from buckwheat.session.stored_session import StoredSession
from buckwheat.session.turn_request import TurnRequest
from buckwheat.session.turn_saver import TurnSaver
from buckwheat.turn import Turn

logger = logging.getLogger(__name__)


class TurnRunner:
    """What runs one Turn of a Session: its compaction, its Agent and its storing."""

    def __init__(self, stored_session: StoredSession) -> None:
        """Create a TurnRunner.

        Args:
            stored_session: The Session as the store holds it.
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
            TurnFailedError: If the Turn fails; it is stored first if it has a model call.
            asyncio.CancelledError: If cancelled; a Turn with a model call is stored first.
        """
        turn_id = uuid4().hex
        with bind_turn(turn_id, request.agent.name):
            started = time.monotonic()
            conversation = await self._stored_session.get_conversation()
            completion_runner = CompletionRunner()
            response_messages: list[Message] = []
            error: BaseException | None = None
            status = "completed"
            try:
                response_messages = await self._respond(request, conversation, completion_runner)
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
            logger.log(
                logging.WARNING if status == "failed" else logging.INFO,
                "turn_finished",
                extra={
                    **current_turn_fields(),
                    "status": status,
                    "requested_litellm_id": request.effective_model.litellm_id,
                    "offered_tool_names": list(request.effective_tools),
                    "duration_ms": milliseconds_since(started),
                    "input_tokens": turn.spend.input_tokens,
                    "output_tokens": turn.spend.output_tokens,
                    "reasoning_tokens": turn.spend.reasoning_tokens,
                    "cost_usd": turn.spend.cost_usd,
                },
                exc_info=error,
            )
            if turn.model_calls or not turn.is_failed:
                # A failed save ends the Turn with the save's error.
                await self._turn_saver.save(turn)
        if isinstance(error, asyncio.CancelledError):
            raise error
        if error is not None:
            raise TurnFailedError(describe_error(error)) from error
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
        return await request.agent.run(
            completion_runner, request.effective_model, messages, request.effective_tools
        )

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
