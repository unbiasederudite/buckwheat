"""The TurnRunner and the TurnRequest it runs."""

import asyncio
import time
from collections.abc import Mapping
from dataclasses import dataclass

from buckwheat.agents.base import Agent
from buckwheat.compactor import ConfiguredCompactor
from buckwheat.exceptions import TurnFailedError, describe_error
from buckwheat.ledger import SpendLedger
from buckwheat.memory.base import Memory
from buckwheat.messages import Message, TextPart
from buckwheat.model import Model
from buckwheat.tools.base import Tool
from buckwheat.turn import Turn, completed_messages
from buckwheat.turn_saver import TurnSaver


@dataclass(frozen=True)
class TurnRequest:
    """What a Turn needs to run: a checked user message, a Model and the offered Tools."""

    session_id: str
    """The id of the Session."""

    turn_id: str
    """The id of the new Turn."""

    text: str
    """The user's message."""

    model: Model
    """The Model to use."""

    tools: Mapping[str, Tool]
    """The offered Tools, by name."""

    @property
    def user_message(self) -> Message:
        """The user's Message."""
        return Message(role="user", parts=[TextPart(text=self.text)])


class TurnRunner:
    """Runs one Turn of a Session's Agent and stores it, also if it fails."""

    def __init__(
        self,
        agent: Agent,
        memory: Memory,
        turn_saver: TurnSaver,
        compactor: ConfiguredCompactor | None = None,
    ) -> None:
        """Create a TurnRunner.

        Args:
            agent: The Agent that produces the response.
            memory: Where Sessions are stored.
            turn_saver: Stores the finished Turn.
            compactor: Shortens the stored Turns before the Turn; no compaction if omitted.
        """
        self._agent = agent
        self._memory = memory
        self._turn_saver = turn_saver
        self._compactor = compactor

    async def run(self, request: TurnRequest) -> Turn:
        """Run one Turn and store it.

        Args:
            request: The Turn to run.

        Returns:
            The completed Turn.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
            TurnFailedError: If the Turn fails; it is stored first.
            asyncio.CancelledError: If cancelled; the Turn is stored first.
        """
        started = time.monotonic()
        turns = await self._memory.list_turns(request.session_id)
        spend_ledger = SpendLedger()
        response_messages: list[Message] = []
        error: BaseException | None = None
        try:
            response_messages = await self._respond(request, turns, spend_ledger)
        except (Exception, asyncio.CancelledError) as caught:
            error = caught  # Kept, not raised: the failed Turn is stored before the error leaves.
        turn = self._build_turn(request, response_messages, spend_ledger, error)
        await self._turn_saver.save(
            request.session_id,
            turn,
            error=error,
            started=started,
            context_tokens=spend_ledger.context_tokens,
        )
        if isinstance(error, asyncio.CancelledError):
            raise error
        if error is not None:
            raise TurnFailedError(describe_error(error)) from error
        return turn

    async def _respond(
        self,
        request: TurnRequest,
        turns: list[Turn],
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        if self._compactor is not None:
            turns = await self._compactor.compact_turns(
                request.session_id, request.model, turns, spend_ledger
            )
        history = [*completed_messages(turns), request.user_message]
        spend_ledger.limit_calls(self._agent.max_model_calls)  # The summary is not counted.
        return await self._agent.run(
            request.model, history, request.tools, spend_ledger=spend_ledger
        )

    def _build_turn(
        self,
        request: TurnRequest,
        response_messages: list[Message],
        spend_ledger: SpendLedger,
        error: BaseException | None,
    ) -> Turn:
        return Turn(
            turn_id=request.turn_id,
            requested_model_id=request.model.litellm_model_id,
            offered_tool_names=list(request.tools),
            user_message=request.user_message,
            response_messages=response_messages,
            spend=spend_ledger.spend,
            error_message=None if error is None else describe_error(error),
        )
