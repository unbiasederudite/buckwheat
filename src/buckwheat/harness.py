"""The Harness, the entry point of the library."""

import logging

from buckwheat.exceptions import SessionNotFoundError
from buckwheat.session import Session
from buckwheat.session.stored_session import StoredSession
from buckwheat.session_stores.base import SessionStore

logger = logging.getLogger(__name__)


class Harness:
    """The entry point that creates, gets and deletes Sessions."""

    def __init__(self, session_store: SessionStore) -> None:
        """Create a Harness.

        Args:
            session_store: The SessionStore that holds the Sessions.
        """
        self._session_store = session_store

    async def create_session(self) -> Session:
        """Create an empty Session.

        Returns:
            The new Session.
        """
        session_id = await self._session_store.create_session()
        logger.info("session_created", extra={"session_id": session_id})
        return Session(StoredSession(self._session_store, session_id))

    async def get_session(self, session_id: str) -> Session:
        """Get an existing Session.

        Args:
            session_id: The id of the Session.

        Returns:
            The Session.

        Raises:
            SessionNotFoundError: If the Session does not exist.
        """
        if not await self._session_store.has_session(session_id):
            msg = f"Session {session_id!r} not found"
            raise SessionNotFoundError(msg)
        return Session(StoredSession(self._session_store, session_id))

    async def delete_session(self, session_id: str) -> None:
        """Delete a Session and its Conversation.

        Args:
            session_id: The id of the Session.

        Raises:
            SessionNotFoundError: If the Session does not exist.
            SessionBusyError: If the Session is running a Turn.
        """
        async with self._session_store.claim_session(session_id):
            await self._session_store.delete_session(session_id)
        logger.info("session_deleted", extra={"session_id": session_id})
