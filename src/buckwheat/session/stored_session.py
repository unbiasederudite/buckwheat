"""The StoredSession, a Session as the store holds it."""

from contextlib import AbstractAsyncContextManager

from buckwheat.conversation import Conversation
from buckwheat.session_stores.base import SessionStore
from buckwheat.turn import Turn


class StoredSession:
    """A Session as the store holds it: its id, its Conversation and its claim."""

    def __init__(self, session_store: SessionStore, id: str) -> None:
        """Create the StoredSession of a Session.

        Args:
            session_store: The SessionStore that holds the Session.
            id: The id of the Session.
        """
        self._session_store = session_store
        self._id = id

    @property
    def id(self) -> str:
        """The id of the Session."""
        return self._id

    async def get_conversation(self) -> Conversation:
        """Get what the Session holds.

        Returns:
            The Conversation.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        return await self._session_store.get_conversation(self._id)

    async def add_turn(self, turn: Turn) -> None:
        """Append a Turn to the Session.

        Args:
            turn: The Turn to append.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        await self._session_store.add_turn(self._id, turn)

    async def set_conversation(self, conversation: Conversation) -> None:
        """Replace all the Session holds.

        Args:
            conversation: The new Conversation.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        await self._session_store.set_conversation(self._id, conversation)

    def claim(self) -> AbstractAsyncContextManager[None]:
        """Claim the Session within an `async with` block, so that no one else can.

        Returns:
            An async context manager that holds the claim.

        Raises:
            SessionNotFoundError: If the Session does not exist, when the claim is entered.
            SessionBusyError: If the Session is already claimed, when the claim is entered.
        """
        return self._session_store.claim_session(self._id)
