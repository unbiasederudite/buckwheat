"""The contract every Memory backend fulfils."""

from typing import Protocol

from agent.registry import Registry
from agent.turn import Turn


class Memory(Protocol):
    """Stores the Turns of each Session."""

    async def create_session(self) -> str:
        """Create an empty Session.

        Returns:
            The new Session's id.
        """
        ...

    async def list_sessions(self) -> list[str]:
        """List all Sessions.

        Returns:
            The Session ids, oldest first.
        """
        ...

    async def delete_session(self, session_id: str) -> None:
        """Delete a Session and its Turns.

        Args:
            session_id: The Session to delete.
        """
        ...

    async def add_turn(self, session_id: str, turn: Turn) -> None:
        """Append a Turn to a Session.

        Args:
            session_id: The Session to append to.
            turn: The Turn to append.
        """
        ...

    async def list_turns(self, session_id: str) -> list[Turn]:
        """Read a Session's Turns.

        Args:
            session_id: The Session to read.

        Returns:
            The Session's Turns, oldest first.
        """
        ...


memory_registry = Registry[Memory]("memory", package_name="agent.memory")
