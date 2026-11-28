"""A Memory backend that keeps Sessions in process memory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import override
from uuid import uuid4

from pydantic import PrivateAttr

from agent.exceptions import SessionBusyError, SessionNotFoundError
from agent.memory.base import Memory
from agent.turn import Turn


@dataclass
class _StoredSession:
    agent_name: str
    turns: list[Turn] = field(default_factory=list)
    context_tokens: int | None = None


@Memory.register_plugin("in_memory")
class InMemoryMemory(Memory):
    """A Memory that keeps Sessions in a dict; everything is lost when the process ends."""

    _sessions: dict[str, _StoredSession] = PrivateAttr(default_factory=dict)
    _busy_session_ids: set[str] = PrivateAttr(default_factory=set)

    @override
    async def create_session(self, agent_name: str) -> str:
        session_id = uuid4().hex
        self._sessions[session_id] = _StoredSession(agent_name)
        return session_id

    @override
    async def get_agent_name(self, session_id: str) -> str:
        return self._find(session_id).agent_name

    @override
    async def list_sessions(self) -> list[str]:
        return list(self._sessions)

    @override
    async def delete_session(self, session_id: str) -> None:
        self._find(session_id)
        del self._sessions[session_id]

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        self._find(session_id).turns.append(turn)

    @override
    async def list_turns(self, session_id: str) -> list[Turn]:
        return list(self._find(session_id).turns)

    @override
    async def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        stored = self._find(session_id)
        stored.turns = list(turns)
        stored.context_tokens = None

    @override
    async def set_context_tokens(self, session_id: str, context_tokens: int) -> None:
        self._find(session_id).context_tokens = context_tokens

    @override
    async def get_context_tokens(self, session_id: str) -> int | None:
        return self._find(session_id).context_tokens

    @override
    @asynccontextmanager
    async def turn_slot(self, session_id: str) -> AsyncIterator[None]:
        self._find(session_id)
        if session_id in self._busy_session_ids:
            msg = f"Session {session_id!r} is busy"
            raise SessionBusyError(msg)
        self._busy_session_ids.add(session_id)
        try:
            yield
        finally:
            self._busy_session_ids.discard(session_id)

    def _find(self, session_id: str) -> _StoredSession:
        try:
            return self._sessions[session_id]
        except KeyError:
            msg = f"Session {session_id!r} not found"
            raise SessionNotFoundError(msg) from None
