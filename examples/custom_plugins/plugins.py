"""One custom plugin of each base class, written with only the public imports."""

import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, override

from pydantic import PrivateAttr

from buckwheat import (
    Agent,
    Compaction,
    Memory,
    Message,
    Model,
    Part,
    SessionBusyError,
    SessionNotFoundError,
    Spend,
    SpendLedger,
    Tool,
    ToolCallPart,
    ToolFailedError,
    ToolResultPart,
    Turn,
)


@Agent.register_plugin("tool_loop")
class ToolLoopAgent(Agent):
    """Calls the model and runs the tools it asks for."""

    @override
    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        added: list[Message] = []
        while True:
            reply = await model.acomplete(
                self.instructions, history + added, tools, spend_ledger=spend_ledger
            )
            added.append(reply)
            calls = [part for part in reply.parts if isinstance(part, ToolCallPart)]
            if not calls:
                return added
            results: list[Part] = []
            for call in calls:
                results.append(await self._run_tool(call, tools))
            added.append(Message(role="tool", parts=results))

    async def _run_tool(self, call: ToolCallPart, tools: Mapping[str, Tool]) -> ToolResultPart:
        # The model reads an error as the call's result, and can try again or answer.
        if call.tool_name not in tools:
            text, is_error = f"Unknown tool {call.tool_name!r}", True
        else:
            try:
                text, is_error = (
                    await tools[call.tool_name].call(call.tool_name, call.arguments),
                    False,
                )
            except ToolFailedError as error:
                text, is_error = str(error), True
        return ToolResultPart(tool_call_id=call.tool_call_id, text=text, is_error=is_error)


@Tool.register_plugin("shout")
class ShoutTool(Tool):
    """Writes a word in capitals."""

    @property
    @override
    def description(self) -> str:
        return "Write a word in capitals."

    @property
    @override
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}

    @override
    async def _call(self, arguments: Mapping[str, Any]) -> str:
        if "word" not in arguments:
            msg = "Cannot run tool: no word"
            raise ToolFailedError(msg)
        return str(arguments["word"]).upper()


@Compaction.register_plugin("keep_last_turn")
class KeepLastTurn(Compaction):
    """Keeps only the last Turn, carrying the spend of the Turns it replaces."""

    @override
    def should_compact(
        self, turns: list[Turn], *, context_tokens: int | None, context_window: int | None
    ) -> bool:
        return len(turns) > 1

    @override
    async def compact(
        self, turns: list[Turn], *, model: Model, spend_ledger: SpendLedger
    ) -> list[Turn]:
        spend: dict[str, Spend] = {}
        for turn in turns:
            for answered_model_id, turn_spend in turn.spend.items():
                total = spend.get(answered_model_id)
                spend[answered_model_id] = turn_spend if total is None else total + turn_spend
        return [turns[-1].model_copy(update={"spend": spend})]


@Memory.register_plugin("dict")
class DictMemory(Memory):
    """Keeps Sessions in dictionaries."""

    _agent_names: dict[str, str] = PrivateAttr(default_factory=dict)
    _turns: dict[str, list[Turn]] = PrivateAttr(default_factory=dict)
    _context_tokens: dict[str, int] = PrivateAttr(default_factory=dict)
    _busy: set[str] = PrivateAttr(default_factory=set)

    @override
    async def create_session(self, agent_name: str) -> str:
        session_id = uuid.uuid4().hex
        self._agent_names[session_id] = agent_name
        self._turns[session_id] = []
        return session_id

    @override
    async def get_agent_name(self, session_id: str) -> str:
        self._check(session_id)
        return self._agent_names[session_id]

    @override
    async def list_sessions(self) -> list[str]:
        return list(self._agent_names)

    @override
    async def delete_session(self, session_id: str) -> None:
        self._check(session_id)
        del self._agent_names[session_id], self._turns[session_id]

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        self._check(session_id)
        self._turns[session_id].append(turn)

    @override
    async def list_turns(self, session_id: str) -> list[Turn]:
        self._check(session_id)
        return list(self._turns[session_id])

    @override
    async def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        self._check(session_id)
        self._turns[session_id] = list(turns)
        self._context_tokens.pop(session_id, None)

    @override
    async def set_context_tokens(self, session_id: str, context_tokens: int) -> None:
        self._check(session_id)
        self._context_tokens[session_id] = context_tokens

    @override
    async def get_context_tokens(self, session_id: str) -> int | None:
        self._check(session_id)
        return self._context_tokens.get(session_id)

    @override
    def turn_slot(self, session_id: str) -> AbstractAsyncContextManager[None]:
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
        if session_id not in self._agent_names:
            msg = f"Session {session_id!r} not found"
            raise SessionNotFoundError(msg)
