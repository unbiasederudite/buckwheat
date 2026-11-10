"""Sessions: one conversation, with the Turns run in it."""

from collections.abc import Mapping

from agent.agents.base import Agent
from agent.cost import Cost
from agent.exceptions import NotAllowedError, TurnFailedError, describe_error
from agent.ledger import SpendLedger
from agent.memory.base import Memory
from agent.messages import Message, TextPart
from agent.model import Model
from agent.tools.base import Tool
from agent.turn import Turn
from agent.usage import Usage


class Session:
    """One conversation, run by one Agent, whose Turns are kept in a Memory."""

    def __init__(
        self,
        session_id: str,
        agent: Agent,
        models: Mapping[str, Model],
        tools: Mapping[str, Tool],
        memory: Memory,
    ) -> None:
        """Create a Session handle.

        Args:
            session_id: The Session's id.
            agent: The Agent that runs the Session's Turns.
            models: The available Models, by name.
            tools: The available Tools, by name.
            memory: Where the Session's Turns are stored.
        """
        self._session_id = session_id
        self._agent = agent
        self._models = models
        self._tools = tools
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
        """Total the cost of the Session.

        Returns:
            The summed Cost of all the Session's Turns.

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
        """Run one Turn with the Session's Agent.

        Args:
            text: The user's message.
            requested_model_name: Name of the Model to use; the Agent's own if omitted.
            offered_tool_names: Names of the Tools to use instead of the Agent's own; an empty
                list means no Tools.

        Returns:
            The Turn with the user Message and the response.

        Raises:
            SessionNotFoundError: If the Session no longer exists in the Memory.
            NotAllowedError: If the Model or a Tool is unknown.
            SessionBusyError: If the Session is already running a Turn.
            TurnFailedError: If the Agent fails; the failed Turn is stored.
        """
        model_name = (
            self._agent.model_name if requested_model_name is None else requested_model_name
        )
        if model_name not in self._models:
            msg = f"Unknown model {model_name!r}"
            raise NotAllowedError(msg)
        tool_names = self._agent.tool_names if offered_tool_names is None else offered_tool_names
        tools = self._find_tools(tool_names)
        async with self._memory.turn_slot(self.session_id):
            user_message = Message(role="user", parts=[TextPart(text=text)])
            history = [*await self.history(), user_message]
            model = self._models[model_name]
            spend_ledger = SpendLedger()
            response_messages, error = await self._run(model, history, tools, spend_ledger)
            error_message = None if error is None else describe_error(error)
            turn = Turn(
                requested_model_id=model.litellm_model_id,
                offered_tool_names=tool_names,
                user_message=user_message,
                response_messages=response_messages,
                spend=spend_ledger.spend,
                error_message=error_message,
            )
            await self._memory.add_turn(self.session_id, turn)
        if error is not None:
            raise TurnFailedError(error_message) from error
        return turn

    def _find_tools(self, tool_names: list[str]) -> dict[str, Tool]:
        tools: dict[str, Tool] = {}
        for tool_name in tool_names:
            if tool_name not in self._tools:
                msg = f"Unknown tool {tool_name!r}"
                raise NotAllowedError(msg)
            tools[tool_name] = self._tools[tool_name]
        return tools

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        spend_ledger: SpendLedger,
    ) -> tuple[list[Message], Exception | None]:
        try:
            return await self._agent.run(model, history, tools, spend_ledger=spend_ledger), None
        except Exception as error:
            return [], error
