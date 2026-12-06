"""The Session."""

from collections.abc import Mapping
from uuid import uuid4

from buckwheat.agents.base import Agent
from buckwheat.cost import Cost
from buckwheat.exceptions import NotAllowedError
from buckwheat.logs import bind_turn
from buckwheat.memory.base import Memory
from buckwheat.messages import Message
from buckwheat.model import Model
from buckwheat.tools.base import Tool
from buckwheat.turn import Turn, completed_messages
from buckwheat.turn_runner import TurnRequest, TurnRunner
from buckwheat.usage import Usage


class Session:
    """A conversation that keeps one Agent for its whole life."""

    def __init__(
        self,
        session_id: str,
        agent_name: str,
        agent: Agent,
        models: Mapping[str, Model],
        tools: Mapping[str, Tool],
        memory: Memory,
        turn_runner: TurnRunner,
    ) -> None:
        """Create an object for a stored Session.

        Args:
            session_id: The id of the Session.
            agent_name: The name of the Session's Agent.
            agent: The Session's Agent.
            models: The Models, by name.
            tools: The Tools, by name.
            memory: Where Sessions are stored.
            turn_runner: Runs a Turn of the Agent and stores it.
        """
        self._session_id = session_id
        self._agent_name = agent_name
        self._agent = agent
        self._models = models
        self._tools = tools
        self._memory = memory
        self._turn_runner = turn_runner

    @property
    def session_id(self) -> str:
        """The id of the Session."""
        return self._session_id

    async def history(self) -> list[Message]:
        """Get the Messages of the completed Turns.

        Returns:
            The Messages, oldest first.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        return completed_messages(await self._memory.list_turns(self.session_id))

    async def usage(self) -> Usage:
        """Total the tokens consumed in the Session.

        Returns:
            The total Usage of all Turns.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        turns = await self._memory.list_turns(self.session_id)
        return sum((turn.usage for turn in turns), Usage())

    async def cost(self) -> Cost:
        """Total the cost of the Session.

        Returns:
            The total Cost of all Turns.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
        """
        turns = await self._memory.list_turns(self.session_id)
        return sum((turn.cost for turn in turns), Cost())

    async def send_turn(
        self,
        text: str,
        requested_model_name: str | None = None,
        offered_tool_names: list[str] | None = None,
    ) -> Turn:
        """Run one Turn.

        Args:
            text: The user's message.
            requested_model_name: The name of the Model to use; the Agent's default if omitted.
            offered_tool_names: The names of the Tools to offer; the Agent's defaults if omitted,
                none if empty.

        Returns:
            The completed Turn.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
            NotAllowedError: If the message is blank, a Model or Tool is unknown, or a Tool is
                listed twice.
            SessionBusyError: If the Session is already running a Turn.
            TurnFailedError: If the Turn fails; it is stored first.
            asyncio.CancelledError: If cancelled; a started Turn is stored first.
        """
        self._check_message(text)
        model = self._get_model(requested_model_name)
        tool_names = self._agent.tool_names if offered_tool_names is None else offered_tool_names
        tools = self._get_tools(tool_names)
        async with self._memory.turn_slot(self.session_id):
            turn_id = uuid4().hex
            with bind_turn(self.session_id, turn_id, self._agent_name):
                request = TurnRequest(self.session_id, turn_id, text, model, tools)
                return await self._turn_runner.run(request)

    def _check_message(self, text: str) -> None:
        if not text.strip():
            msg = "Cannot send message: it is empty"
            raise NotAllowedError(msg)

    def _get_model(self, requested_model_name: str | None) -> Model:
        model_name = (
            self._agent.model_name if requested_model_name is None else requested_model_name
        )
        if model_name not in self._models:
            msg = f"Unknown model {model_name!r}"
            raise NotAllowedError(msg)
        return self._models[model_name]

    def _get_tools(self, tool_names: list[str]) -> dict[str, Tool]:
        tools: dict[str, Tool] = {}
        for tool_name in tool_names:
            if tool_name not in self._tools:
                msg = f"Unknown tool {tool_name!r}"
                raise NotAllowedError(msg)
            if tool_name in tools:
                msg = f"Tool {tool_name!r} is listed twice"
                raise NotAllowedError(msg)
            tools[tool_name] = self._tools[tool_name]
        return tools
