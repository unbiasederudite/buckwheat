"""The Harness."""

import logging
from collections.abc import Mapping

from buckwheat.agents.base import Agent
from buckwheat.compaction.base import Compaction
from buckwheat.compactor import ConfiguredCompactor
from buckwheat.exceptions import NotAllowedError
from buckwheat.memory.base import Memory
from buckwheat.model import Model
from buckwheat.session import Session
from buckwheat.tools.base import Tool
from buckwheat.turn_runner import TurnRunner
from buckwheat.turn_saver import TurnSaver

logger = logging.getLogger(__name__)


class Harness:
    """The entry point that creates Sessions and gets existing ones."""

    def __init__(
        self,
        agents: Mapping[str, Agent],
        models: Mapping[str, Model],
        tools: Mapping[str, Tool],
        memory: Memory,
        compaction: Compaction | None = None,
    ) -> None:
        """Create a Harness.

        Args:
            agents: The Agents, by name.
            models: The Models, by name.
            tools: The Tools, by name.
            memory: Where Sessions are stored.
            compaction: How Session histories are shortened; no compaction if omitted.
        """
        self._agents = agents
        self._models = models
        self._tools = tools
        self._memory = memory
        self._compactor = (
            None if compaction is None else ConfiguredCompactor(compaction, models, memory)
        )
        self._turn_saver = TurnSaver(memory)

    async def create_session(self, agent_name: str) -> Session:
        """Create an empty Session.

        Args:
            agent_name: The name of the Session's Agent.

        Returns:
            The new Session.

        Raises:
            NotAllowedError: If the Agent is unknown.
        """
        if agent_name not in self._agents:
            msg = f"Unknown agent {agent_name!r}"
            raise NotAllowedError(msg)
        agent = self._agents[agent_name]
        session_id = await self._memory.create_session(agent_name)
        logger.info("session_created", extra={"session_id": session_id, "agent_name": agent_name})
        return self._session(session_id, agent_name, agent)

    async def get_session(self, session_id: str) -> Session:
        """Get an existing Session.

        Args:
            session_id: The id of the Session.

        Returns:
            The Session.

        Raises:
            SessionNotFoundError: If the Session does not exist.
            NotAllowedError: If the Session's Agent is no longer configured.
        """
        agent_name = await self._memory.get_agent_name(session_id)
        if agent_name not in self._agents:
            msg = f"Unknown agent {agent_name!r}"
            raise NotAllowedError(msg)
        agent = self._agents[agent_name]
        return self._session(session_id, agent_name, agent)

    def _session(self, session_id: str, agent_name: str, agent: Agent) -> Session:
        return Session(
            session_id,
            agent_name,
            agent,
            self._models,
            self._tools,
            self._memory,
            TurnRunner(agent, self._memory, self._turn_saver, self._compactor),
        )
