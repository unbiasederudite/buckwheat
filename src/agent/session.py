"""Sessions: one conversation, with the Turns run in it."""

from collections.abc import Mapping

from agent.agents.base import Agent, AgentResult
from agent.cost import Cost
from agent.exceptions import AgentFailedError, NotAllowedError, TurnFailedError, describe_error
from agent.memory.base import Memory
from agent.messages import Message, TextPart
from agent.model import Model
from agent.turn import Turn
from agent.usage import Usage


class Session:
    """One conversation, run by one Agent, whose Turns are kept in a Memory."""

    def __init__(
        self,
        session_id: str,
        agent: Agent,
        models: Mapping[str, Model],
        memory: Memory,
    ) -> None:
        """Create a Session handle.

        Args:
            session_id: The Session's id.
            agent: The Agent that runs the Session's Turns.
            models: The available Models, by name.
            memory: Where the Session's Turns are stored.
        """
        self._session_id = session_id
        self._agent = agent
        self._models = models
        self._memory = memory

    @property
    def session_id(self) -> str:
        """The Session's id in the Memory."""
        return self._session_id

    async def history(self) -> list[Message]:
        """Read the Messages of the completed Turns.

        Returns:
            The Messages of the completed Turns, oldest first.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        turns = await self._memory.list_turns(self.session_id)
        return [
            message
            for turn in turns
            if turn.error_message is None
            for message in (turn.user_message, *turn.response_messages)
        ]

    async def usage(self) -> Usage:
        """Total the tokens consumed by the Session.

        Returns:
            The summed Usage of all the Session's Turns.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        turns = await self._memory.list_turns(self.session_id)
        return sum((turn.usage for turn in turns), Usage())

    async def cost(self) -> Cost:
        """Total the estimated cost of the Session.

        Returns:
            The summed Cost of all the Session's Turns.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        turns = await self._memory.list_turns(self.session_id)
        return sum((turn.cost for turn in turns), Cost())

    async def send_turn(self, text: str, requested_model_name: str | None = None) -> Turn:
        """Run one Turn with the Session's Agent.

        Args:
            text: The user's message.
            requested_model_name: Name of the Model to use; the Agent's own if omitted.

        Returns:
            The Turn with the user Message and the response.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
            NotAllowedError: If the Model is unknown.
            SessionBusyError: If the Session is already running a Turn.
            TurnFailedError: If the Agent fails; the failed Turn is stored.
        """
        model_name = (
            self._agent.model_name if requested_model_name is None else requested_model_name
        )
        if model_name not in self._models:
            msg = f"Unknown model {model_name!r}"
            raise NotAllowedError(msg)
        async with self._memory.turn_slot(self.session_id):
            user_message = Message(role="user", parts=[TextPart(text=text)])
            history = [*await self.history(), user_message]
            model = self._models[model_name]
            agent_result, error = await self._run(model, history)
            error_message = None if error is None else describe_error(error)
            turn = Turn(
                model_name=model_name,
                user_message=user_message,
                response_messages=agent_result.response_messages,
                usage=agent_result.usage,
                cost=model.cost(agent_result.usage),
                error_message=error_message,
            )
            await self._memory.add_turn(self.session_id, turn)
        if error is not None:
            raise TurnFailedError(error_message) from error
        return turn

    async def _run(
        self, model: Model, history: list[Message]
    ) -> tuple[AgentResult, Exception | None]:
        try:
            return await self._agent.run(model, history), None
        except Exception as error:
            usage = error.usage if isinstance(error, AgentFailedError) else Usage()
            return AgentResult(response_messages=[], usage=usage), error
