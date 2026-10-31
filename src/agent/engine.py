"""Runs Turns."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Self

from agent.agent import Agent
from agent.config import Config
from agent.exceptions import ConfigError, FrameworkFailed, NotAllowed, SessionBusy, TurnFailed
from agent.frameworks.base import Framework, FrameworkResult, framework_registry
from agent.memory.base import Memory, memory_registry
from agent.messages import Message, TextPart
from agent.turn import Turn
from agent.usage import Usage


class Engine:
    """Runs Turns through the Agents' Frameworks, keeping Sessions in a Memory."""

    def __init__(
        self,
        frameworks: dict[str, Framework],
        agents: dict[str, Agent],
        memory: Memory,
    ) -> None:
        """Create an Engine.

        Args:
            frameworks: The available Frameworks, by name.
            agents: The available Agents, by name.
            memory: Where Sessions are stored.

        Raises:
            ConfigError: If an Agent names a Framework that is not available.
        """
        for name, agent in agents.items():
            if agent.framework not in frameworks:
                msg = f"Agent {name!r} names unknown framework {agent.framework!r}"
                raise ConfigError(msg)
        self._frameworks = frameworks
        self._agents = agents
        self._memory = memory
        self._busy: set[str] = set()

    @classmethod
    def from_config(cls, config: Config) -> Self:
        """Build an Engine from a validated Config.

        Args:
            config: The Config to build from.

        Returns:
            An Engine with the configured Frameworks, Agents and Memory.

        Raises:
            ConfigError: If a Framework or the Memory cannot be created.
        """
        frameworks = {
            name: framework_registry.build(spec) for name, spec in config.frameworks.items()
        }
        return cls(frameworks, dict(config.agents), memory_registry.build(config.memory))

    async def create_session(self) -> str:
        """Create an empty Session.

        Returns:
            The new Session's id.
        """
        return await self._memory.create_session()

    async def history(self, session_id: str) -> list[Message]:
        """Read the Messages of a Session's completed Turns.

        Args:
            session_id: The Session to read.

        Returns:
            The Messages of the completed Turns, oldest first.

        Raises:
            SessionNotFound: If the Session does not exist.
        """
        turns = await self._memory.turns(session_id)
        return [
            message
            for turn in turns
            if turn.error is None
            for message in (turn.user, *turn.response)
        ]

    async def usage(self, session_id: str) -> Usage:
        """Total the tokens consumed by a Session.

        Args:
            session_id: The Session to total.

        Returns:
            The summed Usage of all the Session's Turns.

        Raises:
            SessionNotFound: If the Session does not exist.
        """
        turns = await self._memory.turns(session_id)
        return sum((turn.usage for turn in turns), Usage())

    async def send_turn(
        self, session_id: str, text: str, agent: str, model: str | None = None
    ) -> Turn:
        """Run one Turn in a Session.

        Args:
            session_id: The Session to run the Turn in.
            text: The user's message.
            agent: Name of the Agent to run.
            model: Name of the Model to use; the Agent's default if omitted.

        Returns:
            The Turn with the user Message and the response.

        Raises:
            SessionNotFound: If the Session does not exist.
            NotAllowed: If the Agent is unknown or does not allow the Model.
            SessionBusy: If the Session is already running a Turn.
            TurnFailed: If the Framework failed; the Turn is stored without a response.
        """
        resolved_agent, resolved_model = self._resolve(agent, model)
        with self._turn_slot(session_id):
            user = Message(role="user", parts=[TextPart(text=text)])
            history = [*await self.history(session_id), user]
            result, error = await self._run(resolved_agent, resolved_model, history)
            turn = Turn(
                agent=agent,
                model=resolved_model,
                user=user,
                response=result.response,
                usage=result.usage,
                error=None if error is None else _describe(error),
            )
            await self._memory.add_turn(session_id, turn)
        if error is not None:
            raise TurnFailed(_describe(error)) from error
        return turn

    def _resolve(self, agent: str, model: str | None) -> tuple[Agent, str]:
        resolved_agent = self._agents.get(agent)
        if resolved_agent is None:
            msg = f"Unknown agent: {agent}"
            raise NotAllowed(msg)
        resolved_model = model or resolved_agent.default_model
        if resolved_model not in resolved_agent.models:
            msg = f"Agent {agent!r} does not allow model {resolved_model!r}"
            raise NotAllowed(msg)
        return resolved_agent, resolved_model

    @contextmanager
    def _turn_slot(self, session_id: str) -> Iterator[None]:
        if session_id in self._busy:
            raise SessionBusy(session_id)
        self._busy.add(session_id)
        try:
            yield
        finally:
            self._busy.discard(session_id)

    async def _run(
        self, agent: Agent, model: str, history: list[Message]
    ) -> tuple[FrameworkResult, Exception | None]:
        framework = self._frameworks[agent.framework]
        try:
            return await framework.run(agent, model, history), None
        except Exception as error:
            usage = error.usage if isinstance(error, FrameworkFailed) else Usage()
            return FrameworkResult(response=[], usage=usage), error


def _describe(error: Exception) -> str:
    name = type(error).__name__
    return f"{name}: {error}" if str(error) else name
