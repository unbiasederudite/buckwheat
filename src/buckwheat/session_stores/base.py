"""The base of SessionStore plugins."""

from abc import abstractmethod
from contextlib import AbstractAsyncContextManager
from typing import ClassVar

from buckwheat.conversation import Conversation
from buckwheat.plugin import Plugin
from buckwheat.registry import PluginRegistry
from buckwheat.turn import Turn


class SessionStore(Plugin, package_name="buckwheat.session_stores"):
    """The storage of Sessions and their Conversation."""

    registry: ClassVar[PluginRegistry["SessionStore"]]

    @abstractmethod
    async def create_session(self) -> str:
        """Create an empty Session.

        Returns:
            The id of the new Session.
        """

    @abstractmethod
    async def get_sessions(self) -> list[str]:
        """Get the ids of all Sessions.

        Returns:
            The ids of the Sessions, oldest first.
        """

    @abstractmethod
    async def has_session(self, session_id: str) -> bool:
        """Check whether a Session exists.

        Args:
            session_id: The id of the Session.

        Returns:
            True if the Session exists.
        """

    @abstractmethod
    async def delete_session(self, session_id: str) -> None:
        """Delete a Session and its Conversation.

        Args:
            session_id: The id of the Session.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    async def get_conversation(self, session_id: str) -> Conversation:
        """Get what a Session holds.

        Args:
            session_id: The id of the Session.

        Returns:
            The Session's Conversation.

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
    async def set_conversation(self, session_id: str, conversation: Conversation) -> None:
        """Replace all a Session holds: its Compaction and its Turns.

        Args:
            session_id: The id of the Session.
            conversation: The new Conversation.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """

    @abstractmethod
    def claim_session(self, session_id: str) -> AbstractAsyncContextManager[None]:
        """Claim a Session for one Turn.

        Args:
            session_id: The id of the Session.

        Returns:
            An async context manager that holds the claim.

        Raises:
            SessionNotFoundError: If the Session does not exist.
            SessionBusyError: If the Session is already claimed.
        """
