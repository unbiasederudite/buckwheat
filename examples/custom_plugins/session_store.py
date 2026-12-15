"""A custom SessionStore that keeps Sessions in dictionaries."""

# Use it: `Harness(DictSessionStore())`

import uuid
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import override

from pydantic import PrivateAttr

from buckwheat import (
    Conversation,
    SessionBusyError,
    SessionNotFoundError,
    SessionStore,
    Turn,
)


class DictSessionStore(SessionStore):
    """A SessionStore that keeps Sessions in dictionaries."""

    _conversations: dict[str, Conversation] = PrivateAttr(default_factory=dict)
    _busy: set[str] = PrivateAttr(default_factory=set)

    @override
    async def create_session(self) -> str:
        session_id = uuid.uuid4().hex
        self._conversations[session_id] = Conversation()
        return session_id

    @override
    async def get_sessions(self) -> list[str]:
        return list(self._conversations)

    @override
    async def has_session(self, session_id: str) -> bool:
        return session_id in self._conversations

    @override
    async def delete_session(self, session_id: str) -> None:
        self._check(session_id)
        del self._conversations[session_id]

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        self._check(session_id)
        conversation = self._conversations[session_id]
        self._conversations[session_id] = conversation.model_copy(
            update={"turns": [*conversation.turns, turn]}
        )

    @override
    async def get_conversation(self, session_id: str) -> Conversation:
        self._check(session_id)
        # A copy, so a caller cannot change what is stored.
        return self._conversations[session_id].model_copy(deep=True)

    @override
    async def set_conversation(self, session_id: str, conversation: Conversation) -> None:
        self._check(session_id)
        self._conversations[session_id] = conversation.model_copy(deep=True)

    # Only one Turn at a time may run in a Session.
    @override
    def claim_session(self, session_id: str) -> AbstractAsyncContextManager[None]:
        @asynccontextmanager
        async def slot() -> AsyncIterator[None]:
            self._check(session_id)
            if session_id in self._busy:
                msg = f"Session {session_id!r} is busy"
                raise SessionBusyError(msg)
            self._busy.add(session_id)
            try:
                yield
            finally:
                self._busy.discard(session_id)

        return slot()

    def _check(self, session_id: str) -> None:
        if session_id not in self._conversations:
            msg = f"Session {session_id!r} not found"
            raise SessionNotFoundError(msg)
