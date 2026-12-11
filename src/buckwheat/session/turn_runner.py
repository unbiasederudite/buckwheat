"""The TurnRunner and the TurnRequest it runs."""

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import uuid4

from buckwheat.agents.base import Agent
from buckwheat.conversation import Conversation
from buckwheat.exceptions import NotAllowedError, TurnFailedError, describe_error
from buckwheat.ledger import SpendLedger
from buckwheat.logs import bind_turn, current_turn_fields, milliseconds_since
from buckwheat.messages import Message, TextPart
from buckwheat.model import Model
from buckwheat.names import find_repeated_name
from buckwheat.session.compaction_runner import CompactionRequest, CompactionRunner
from buckwheat.session.stored_session import StoredSession
from buckwheat.session.turn_saver import TurnSaver
from buckwheat.tools.base import Tool
from buckwheat.turn import Turn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnRequest:
    """What differs between Turns: the Agent, a checked user message, and a Model and Tools."""

    agent: Agent
    """The Agent that runs the Turn."""

    prompt: str
    """The user's message."""

    model: Model | None = None
    """The Model to use; the Agent's if None."""

    tools: Sequence[Tool] | None = None
    """The offered Tools; the Agent's if None, none if empty."""

    def __post_init__(self) -> None:
        """Refuse a request that cannot be run.

        Raises:
            NotAllowedError: If the message is blank or a Tool is listed twice.
        """
        if not self.prompt.strip():
            msg = "Cannot send message: it is empty"
            raise NotAllowedError(msg)
        repeated_name = find_repeated_name(self.tools or [])
        if repeated_name is not None:
            msg = f"Tool {repeated_name!r} is listed twice"
            raise NotAllowedError(msg)

    @property
    def effective_model(self) -> Model:
        """The Model of the Turn."""
        return self.agent.model if self.model is None else self.model

    @property
    def effective_tools(self) -> dict[str, Tool]:
        """The Tools the Turn offers, by name."""
        tools = self.agent.tools if self.tools is None else self.tools
        return {tool.name: tool for tool in tools}

    @property
    def user_message(self) -> Message:
        """The user's Message."""
        return Message(role="user", parts=[TextPart(text=self.prompt)])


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
        """Run one Turn and store it, also a failed one in which a model call was recorded.

        Args:
            request: The Turn to run.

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
            spend_ledger = SpendLedger()
            response_messages: list[Message] = []
            error: BaseException | None = None
            status = "completed"
            try:
                conversation = await self._compact(request, conversation, spend_ledger)
                response_messages = await self._run_agent(request, conversation, spend_ledger)
            except asyncio.CancelledError as caught:
                error, status = caught, "cancelled"
            except Exception as caught:
                error, status = caught, "failed"
            turn = Turn(
                id=turn_id,
                agent_name=request.agent.name,
                user_message=request.user_message,
                response_messages=response_messages,
                model_calls=spend_ledger.model_calls,
            )
            logger.log(
                logging.WARNING if status == "failed" else logging.INFO,
                "turn_finished",
                extra={
                    **current_turn_fields(),
                    "status": status,
                    "requested_model_id": request.effective_model.litellm_model_id,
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

    async def _run_agent(
        self,
        request: TurnRequest,
        conversation: Conversation,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        messages = [*conversation.context, request.user_message]
        spend_ledger.limit_calls(request.agent.max_model_calls)  # The summary is not counted.
        return await request.agent.run(
            request.effective_model, messages, request.effective_tools, spend_ledger=spend_ledger
        )

    async def _compact(
        self,
        request: TurnRequest,
        conversation: Conversation,
        spend_ledger: SpendLedger,
    ) -> Conversation:
        compactor = request.agent.compactor
        if compactor is None:
            return conversation
        return await self._compaction_runner.compact(
            CompactionRequest(compactor, request.effective_model, conversation, spend_ledger)
        )
