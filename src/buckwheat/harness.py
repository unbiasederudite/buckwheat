"""The Harness."""

import logging
from collections.abc import Sequence

from buckwheat.agents.base import Agent
from buckwheat.exceptions import ConfigError, SessionNotFoundError
from buckwheat.names import find_repeated_name
from buckwheat.plugin import Plugin, check_plugins
from buckwheat.session import Session
from buckwheat.session.stored_session import StoredSession
from buckwheat.session_stores.base import SessionStore

logger = logging.getLogger(__name__)


class Harness:
    """The entry point that creates, gets and deletes Sessions."""

    def __init__(self, agents: Sequence[Agent], store: SessionStore) -> None:
        """Create a Harness, after checking the settings of its plugins.

        Args:
            agents: The Agents. Their names must differ.
            store: Where Sessions are stored.

        Raises:
            ConfigError: If two Agents have the same name, or a plugin fails its check.
        """
        repeated_name = find_repeated_name(agents)
        if repeated_name is not None:
            msg = f"Agent {repeated_name!r} is listed twice"
            raise ConfigError(msg)
        check_plugins(_plugins_of(agents, store))
        self._store = store

    async def create_session(self) -> Session:
        """Create an empty Session.

        Returns:
            The new Session.
        """
        session_id = await self._store.create_session()
        logger.info("session_created", extra={"session_id": session_id})
        return Session(StoredSession(self._store, session_id))

    async def get_session(self, session_id: str) -> Session:
        """Get an existing Session.

        Args:
            session_id: The id of the Session.

        Returns:
            The Session.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        if not await self._store.has_session(session_id):
            msg = f"Session {session_id!r} not found"
            raise SessionNotFoundError(msg)
        return Session(StoredSession(self._store, session_id))

    async def delete_session(self, session_id: str) -> None:
        """Delete a Session and its Turns.

        Args:
            session_id: The id of the Session.

        Raises:
            SessionNotFoundError: If the Session does not exist.
            SessionBusyError: If the Session is running a Turn.
        """
        async with self._store.claim_session(session_id):
            await self._store.delete_session(session_id)
        logger.info("session_deleted", extra={"session_id": session_id})


def _plugins_of(agents: Sequence[Agent], store: SessionStore) -> dict[str, Plugin]:
    tools = {
        f"agents.{agent.name}.tools.{tool.name}": tool for agent in agents for tool in agent.tools
    }
    agent_plugins = {f"agents.{agent.name}": agent for agent in agents}
    compactors = {
        f"agents.{agent.name}.compactor": agent.compactor
        for agent in agents
        if agent.compactor is not None
    }
    return {"session_store": store, **tools, **agent_plugins, **compactors}
