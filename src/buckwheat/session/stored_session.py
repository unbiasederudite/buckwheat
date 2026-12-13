"""The StoredSession."""

from contextlib import AbstractAsyncContextManager

from buckwheat.conversation import Conversation
from buckwheat.session_stores.base import SessionStore
from buckwheat.turn import Turn


class StoredSession:
    """A Session as the store holds it: its id, its Conversation and its claim."""

    def __init__(self, store: SessionStore, id: str) -> None:
        """Create the StoredSession of a Session.

        Args:
            store: Where Sessions are stored.
            id: The id of the Session.
        """
        self._store = store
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
        return await self._store.get_conversation(self._id)

    async def add_turn(self, turn: Turn) -> None:
        """Append a Turn to the Session.

        Args:
            turn: The Turn to append.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        await self._store.add_turn(self._id, turn)

    async def set_conversation(self, conversation: Conversation) -> None:
        """Replace all the Session holds.

        Args:
            conversation: The new Conversation.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        await self._store.set_conversation(self._id, conversation)

    def claim(self) -> AbstractAsyncContextManager[None]:
        """Claim the Session for one Turn within an `async with` block.

        Returns:
            An async context manager that holds the claim.

        Raises:
            SessionNotFoundError: If the Session does not exist, when the claim is entered.
            SessionBusyError: If the Session is already claimed, when the claim is entered.
        """
        return self._store.claim_session(self._id)
