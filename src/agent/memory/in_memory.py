"""A Memory backend that keeps Sessions in process memory."""

from uuid import uuid4

from agent.exceptions import SessionNotFoundError
from agent.memory.base import memory_registry
from agent.turn import Turn


@memory_registry.register("in_memory")
class InMemoryMemory:
    """Keeps Sessions in a dict; everything is lost when the process ends."""

    def __init__(self) -> None:
        """Create an empty Memory."""
        self._sessions: dict[str, list[Turn]] = {}

    async def create_session(self) -> str:
        """Create an empty Session.

        Returns:
            The new Session's id.
        """
        session_id = uuid4().hex
        self._sessions[session_id] = []
        return session_id

    async def list_sessions(self) -> list[str]:
        """List all Sessions.

        Returns:
            The Session ids, oldest first.
        """
        return list(self._sessions)

    async def delete_session(self, session_id: str) -> None:
        """Delete a Session and its Turns.

        Args:
            session_id: The Session to delete.
        """
        self._find(session_id)
        del self._sessions[session_id]

    async def add_turn(self, session_id: str, turn: Turn) -> None:
        """Append a Turn to a Session.

        Args:
            session_id: The Session to append to.
            turn: The Turn to append.
        """
        self._find(session_id).append(turn)

    async def list_turns(self, session_id: str) -> list[Turn]:
        """Read a Session's Turns.

        Args:
            session_id: The Session to read.

        Returns:
            The Session's Turns, oldest first.
        """
        return list(self._find(session_id))

    def _find(self, session_id: str) -> list[Turn]:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise SessionNotFoundError(session_id) from None
