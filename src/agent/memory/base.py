"""The contract every Memory backend fulfils."""

from abc import abstractmethod
from contextlib import AbstractAsyncContextManager
from typing import ClassVar

from agent.plugin import Plugin
from agent.turn import Turn


class Memory(Plugin):
    """The storage of each Session's Turns."""

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "agent.memory"

    @abstractmethod
    async def create_session(self, agent_name: str) -> str:
        """Create an empty Session.

        Args:
            agent_name: Name of the Agent that runs the Session's Turns.

        Returns:
            The new Session's id.
        """

    @abstractmethod
    async def get_agent_name(self, session_id: str) -> str:
        """Read the name of a Session's Agent.

        Args:
            session_id: The Session to read.

        Returns:
            The name of the Agent that runs the Session's Turns.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def list_sessions(self) -> list[str]:
        """List all Sessions.

        Returns:
            The Session ids, oldest first.
        """

    @abstractmethod
    async def delete_session(self, session_id: str) -> None:
        """Delete a Session and its Turns.

        Args:
            session_id: The Session to delete.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        """Append a Turn to a Session.

        Args:
            session_id: The Session to append to.
            turn: The Turn to append.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def list_turns(self, session_id: str) -> list[Turn]:
        """Read a Session's Turns.

        Args:
            session_id: The Session to read.

        Returns:
            The Session's Turns, oldest first.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        """Replace all of a Session's Turns at once, and forget the size of its context.

        Args:
            session_id: The Session to change.
            turns: The Turns the Session keeps, oldest first.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def set_context_tokens(self, session_id: str, context_tokens: int) -> None:
        """Store how many tokens the Session's context had after its last completed Turn.

        Args:
            session_id: The Session to set it for.
            context_tokens: The tokens in and out of that Turn's last model call.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def get_context_tokens(self, session_id: str) -> int | None:
        """Read how many tokens the Session's context had after its last completed Turn.

        Args:
            session_id: The Session to read.

        Returns:
            The tokens, or None if unknown: no Turn has completed since the Session was created
            or its Turns were replaced.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    def turn_slot(self, session_id: str) -> AbstractAsyncContextManager[None]:
        """Claim a Session for one Turn.

        Args:
            session_id: The Session to claim.

        Returns:
            An async context manager that holds the claim.

        Raises:
            SessionNotFoundError: If the Session does not exist.
            SessionBusyError: If the Session is already claimed.
        """
