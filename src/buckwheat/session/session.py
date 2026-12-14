"""The Session, a stored Conversation that runs Turns."""

from collections.abc import Mapping, Sequence
from typing import Any

from buckwheat.agents.base import Agent
from buckwheat.logs import bind_session
from buckwheat.message import Message
from buckwheat.model import Model
from buckwheat.model.spend import Spend
from buckwheat.session.stored_session import StoredSession
from buckwheat.session.turn_request import TurnRequest
from buckwheat.session.turn_runner import TurnRunner
from buckwheat.tools.base import Tool
from buckwheat.turn import Turn


class Session:
    """A stored Conversation that runs Turns."""

    def __init__(self, stored_session: StoredSession) -> None:
        """Create a Session.

        Args:
            stored_session: The StoredSession of the Session.
        """
        self._stored_session = stored_session
        self._turn_runner = TurnRunner(stored_session)

    @property
    def id(self) -> str:
        """The id of the Session."""
        return self._stored_session.id

    async def get_messages(self) -> list[Message]:
        """Get what was said: the Messages of the completed Turns, without any summary.

        Returns:
            The Messages, oldest first.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the SessionStore.
        """
        return (await self._stored_session.get_conversation()).messages

    async def get_spend(self) -> Spend:
        """Get what the Session spent on all its Turns.

        Returns:
            The tokens and cost of the whole Session, including that of compacted Turns.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the SessionStore.
        """
        return (await self._stored_session.get_conversation()).spend

    async def run_turn(
        self,
        agent: Agent,
        prompt: str,
        model: Model | None = None,
        model_params: Mapping[str, Any] | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Turn:
        """Run one Turn.

        Args:
            agent: The Agent that runs the Turn.
            prompt: The text of the user's message.
            model: The Model to use; the Agent's if omitted.
            model_params: Extra arguments for the model calls, over the Agent's and the
                Model's; none if omitted.
            tools: The Tools to offer; the Agent's if omitted, none if empty.

        Returns:
            The completed Turn.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the SessionStore.
            ValueError: If the prompt is blank or a Tool is listed twice.
            SessionBusyError: If the Session is already running a Turn.
            TurnFailedError: If the Turn fails; it is stored first if it has a model call.
            asyncio.CancelledError: If cancelled; a Turn with a model call is stored first.
            Exception: Other errors of the SessionStore pass through unchanged.
        """
        request = TurnRequest(agent, prompt, model, model_params, tools)
        async with self._stored_session.claim():
            with bind_session(self.id):
                return await self._turn_runner.run(request)
