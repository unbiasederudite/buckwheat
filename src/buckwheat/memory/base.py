"""The base of Memory plugins."""

from abc import abstractmethod
from contextlib import AbstractAsyncContextManager
from typing import ClassVar

from buckwheat.plugin import Plugin
from buckwheat.turn import Turn


class Memory(Plugin):
    """The storage of Sessions and their Turns."""

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "buckwheat.memory"

    @abstractmethod
    async def create_session(self, agent_name: str) -> str:
        """Create an empty Session.

        Args:
            agent_name: The name of the Session's Agent.

        Returns:
            The id of the new Session.
        """

    @abstractmethod
    async def get_agent_name(self, session_id: str) -> str:
        """Get the name of a Session's Agent.

        Args:
            session_id: The id of the Session.

        Returns:
            The name of the Agent.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def list_sessions(self) -> list[str]:
        """List all Sessions.

        Returns:
            The ids of the Sessions, oldest first.
        """

    @abstractmethod
    async def delete_session(self, session_id: str) -> None:
        """Delete a Session and its Turns.

        Args:
            session_id: The id of the Session.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        """Append a Turn to a Session.

        Args:
            session_id: The id of the Session.
            turn: The Turn to append.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def list_turns(self, session_id: str) -> list[Turn]:
        """List a Session's Turns.

        Args:
            session_id: The id of the Session.

        Returns:
            The Session's Turns, oldest first.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        """Replace all of a Session's Turns and clear its context size, in one step.

        Args:
            session_id: The id of the Session.
            turns: The new Turns, oldest first.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def set_context_tokens(self, session_id: str, context_tokens: int) -> None:
        """Set the size of a Session's context.

        Args:
            session_id: The id of the Session.
            context_tokens: The size of the context in tokens.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def get_context_tokens(self, session_id: str) -> int | None:
        """Get the size of a Session's context.

        Args:
            session_id: The id of the Session.

        Returns:
            The size in tokens; None if none is stored.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    def turn_slot(self, session_id: str) -> AbstractAsyncContextManager[None]:
        """Claim a Session for one Turn.

        Args:
            session_id: The id of the Session.

        Returns:
            An async context manager that holds the claim.

        Raises:
            SessionNotFoundError: If the Session does not exist.
            SessionBusyError: If the Session is already claimed.
        """
