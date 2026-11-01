"""Runs Turns."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Self

from agent.agent import Agent
from agent.config import Config
from agent.cost import Cost
from agent.exceptions import (
    ConfigError,
    FrameworkFailedError,
    NotAllowedError,
    SessionBusyError,
    TurnFailedError,
)
from agent.frameworks.base import Framework, FrameworkResult, framework_registry
from agent.libraries import apply_library_settings
from agent.memory.base import Memory, memory_registry
from agent.messages import Message, TextPart
from agent.model import Model
from agent.turn import Turn
from agent.usage import Usage


class Engine:
    """Runs Turns through the Agents' Frameworks, keeping Sessions in a Memory."""

    def __init__(
        self,
        frameworks: dict[str, Framework],
        agents: dict[str, Agent],
        models: dict[str, Model],
        memory: Memory,
    ) -> None:
        """Create an Engine.

        Args:
            frameworks: The available Frameworks, by name.
            agents: The available Agents, by name.
            models: The available Models, by name.
            memory: Where Sessions are stored.

        Raises:
            ConfigError: If an Agent names a Framework or Model that is not available.
        """
        for agent_name, agent in agents.items():
            if agent.framework_name not in frameworks:
                msg = f"Agent {agent_name!r} names unknown framework {agent.framework_name!r}"
                raise ConfigError(msg)
            for model_name in agent.allowed_model_names:
                if model_name not in models:
                    msg = f"Agent {agent_name!r} names unknown model {model_name!r}"
                    raise ConfigError(msg)
        self._frameworks = frameworks
        self._agents = agents
        self._models = models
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
            ConfigError: If a library setting is invalid, or a Framework or the Memory
                cannot be created.
        """
        apply_library_settings(config.library_settings)
        frameworks = {
            framework_name: framework_registry.build(framework_entry)
            for framework_name, framework_entry in config.frameworks.items()
        }
        return cls(
            frameworks,
            dict(config.agents),
            dict(config.models),
            memory_registry.build(config.memory),
        )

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
            SessionNotFoundError: If the Session does not exist.
        """
        turns = await self._memory.list_turns(session_id)
        return [
            message
            for turn in turns
            if turn.error_message is None
            for message in (turn.user_message, *turn.response_messages)
        ]

    async def usage(self, session_id: str) -> Usage:
        """Total the tokens consumed by a Session.

        Args:
            session_id: The Session to total.

        Returns:
            The summed Usage of all the Session's Turns.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        turns = await self._memory.list_turns(session_id)
        return sum((turn.usage for turn in turns), Usage())

    async def cost(self, session_id: str) -> Cost:
        """Total the estimated cost of a Session.

        Args:
            session_id: The Session to total.

        Returns:
            The summed Cost of all the Session's Turns; a side is unknown if any Turn's is.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        turns = await self._memory.list_turns(session_id)
        return sum((turn.cost for turn in turns), Cost())

    async def send_turn(
        self, session_id: str, text: str, agent_name: str, requested_model_name: str | None = None
    ) -> Turn:
        """Run one Turn in a Session.

        Args:
            session_id: The Session to run the Turn in.
            text: The user's message.
            agent_name: Name of the Agent to run.
            requested_model_name: Name of the Model to use; the Agent's default if omitted.

        Returns:
            The Turn with the user Message and the response.

        Raises:
            SessionNotFoundError: If the Session does not exist.
            NotAllowedError: If the Agent is unknown or does not allow the Model.
            SessionBusyError: If the Session is already running a Turn.
            TurnFailedError: If the Framework failed; the Turn is stored without a response.
        """
        agent, model_name = self._resolve(agent_name, requested_model_name)
        with self._turn_slot(session_id):
            user_message = Message(role="user", parts=[TextPart(text=text)])
            history = [*await self.history(session_id), user_message]
            model = self._models[model_name]
            framework_result, error = await self._run(agent, model, history)
            turn = Turn(
                agent_name=agent_name,
                model_name=model_name,
                user_message=user_message,
                response_messages=framework_result.response_messages,
                usage=framework_result.usage,
                cost=model.cost(framework_result.usage),
                error_message=None if error is None else _describe(error),
            )
            await self._memory.add_turn(session_id, turn)
        if error is not None:
            raise TurnFailedError(_describe(error)) from error
        return turn

    def _resolve(self, agent_name: str, requested_model_name: str | None) -> tuple[Agent, str]:
        agent = self._agents.get(agent_name)
        if agent is None:
            msg = f"Unknown agent {agent_name!r}"
            raise NotAllowedError(msg)
        model_name = requested_model_name or agent.default_model_name
        if model_name not in agent.allowed_model_names:
            msg = f"Agent {agent_name!r} does not allow model {model_name!r}"
            raise NotAllowedError(msg)
        return agent, model_name

    @contextmanager
    def _turn_slot(self, session_id: str) -> Iterator[None]:
        if session_id in self._busy:
            raise SessionBusyError(session_id)
        self._busy.add(session_id)
        try:
            yield
        finally:
            self._busy.discard(session_id)

    async def _run(
        self, agent: Agent, model: Model, history: list[Message]
    ) -> tuple[FrameworkResult, Exception | None]:
        framework = self._frameworks[agent.framework_name]
        try:
            return await framework.run(agent, model, history), None
        except Exception as error:
            usage = error.usage if isinstance(error, FrameworkFailedError) else Usage()
            return FrameworkResult(response_messages=[], usage=usage), error


def _describe(error: Exception) -> str:
    type_name = type(error).__name__
    return f"{type_name}: {error}" if str(error) else type_name
