"""The `in_memory` SessionStore plugin."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import override
from uuid import uuid4

from pydantic import PrivateAttr

from buckwheat.conversation import Conversation
from buckwheat.exceptions import SessionBusyError, SessionNotFoundError
from buckwheat.session_stores.base import SessionStore
from buckwheat.turn import Turn


@SessionStore.registry.register("in_memory")
class InMemorySessionStore(SessionStore):
    """A SessionStore that loses all Sessions when the process ends."""

    _sessions: dict[str, Conversation] = PrivateAttr(default_factory=dict)
    _busy_session_ids: set[str] = PrivateAttr(default_factory=set)

    @override
    async def create_session(self) -> str:
        session_id = uuid4().hex
        self._sessions[session_id] = Conversation()
        return session_id

    @override
    async def get_sessions(self) -> list[str]:
        return list(self._sessions)

    @override
    async def has_session(self, session_id: str) -> bool:
        return session_id in self._sessions

    @override
    async def delete_session(self, session_id: str) -> None:
        self._find(session_id)
        del self._sessions[session_id]

    @override
    async def get_conversation(self, session_id: str) -> Conversation:
        conversation = self._find(session_id)
        return conversation.model_copy(update={"turns": list(conversation.turns)})

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        conversation = self._find(session_id)
        turns = [*conversation.turns, turn]
        self._sessions[session_id] = conversation.model_copy(update={"turns": turns})

    @override
    async def set_conversation(self, session_id: str, conversation: Conversation) -> None:
        self._find(session_id)
        self._sessions[session_id] = conversation.model_copy(
            update={"turns": list(conversation.turns)}
        )

    @override
    @asynccontextmanager
    async def claim_session(self, session_id: str) -> AsyncIterator[None]:
        self._find(session_id)
        if session_id in self._busy_session_ids:
            msg = f"Session {session_id!r} is busy"
            raise SessionBusyError(msg)
        self._busy_session_ids.add(session_id)
        try:
            yield
        finally:
            self._busy_session_ids.discard(session_id)

    def _find(self, session_id: str) -> Conversation:
        try:
            return self._sessions[session_id]
        except KeyError:
            msg = f"Session {session_id!r} not found"
            raise SessionNotFoundError(msg) from None
