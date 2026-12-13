"""One custom plugin of each base class, written with only the public imports."""

import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, override

from pydantic import PrivateAttr

from buckwheat import (
    Agent,
    Compaction,
    Compactor,
    CompletionRequest,
    CompletionRunner,
    Conversation,
    Message,
    MessagePart,
    Model,
    SessionBusyError,
    SessionNotFoundError,
    SessionStore,
    Tool,
    ToolCallPart,
    ToolFailedError,
    ToolResultPart,
    Turn,
)


@Agent.registry.register("tool_loop")
class ToolLoopAgent(Agent):
    """Calls the model and runs the tools it asks for."""

    @override
    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        added: list[Message] = []
        while True:
            completion = await completion_runner.arun(
                CompletionRequest(model, self.instructions, messages + added, tools)
            )
            reply = completion.message
            added.append(reply)
            calls = [part for part in reply.parts if isinstance(part, ToolCallPart)]
            if not calls:
                return added
            results: list[MessagePart] = []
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
                    await tools[call.tool_name].call(call.arguments),
                    False,
                )
            except ToolFailedError as error:
                text, is_error = str(error), True
        return ToolResultPart(tool_call_id=call.tool_call_id, text=text, is_error=is_error)


@Tool.registry.register("shout")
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


@Compactor.registry.register("keep_last_turn")
class KeepLastTurn(Compactor):
    """Keeps only the last Turn, and what the dropped Turns spent."""

    @override
    def should_compact(self, conversation: Conversation, *, context_window: int | None) -> bool:
        return len(conversation.turns) > 1

    @override
    async def _compact(
        self,
        conversation: Conversation,
        *,
        completion_runner: CompletionRunner,
        model: Model,
    ) -> Conversation:
        dropped = Conversation(compaction=conversation.compaction, turns=conversation.turns[:-1])
        return Conversation(
            compaction=Compaction(spend=dropped.spend), turns=conversation.turns[-1:]
        )


@SessionStore.registry.register("dict")
class DictSessionStore(SessionStore):
    """Keeps Sessions in dictionaries."""

    _histories: dict[str, Conversation] = PrivateAttr(default_factory=dict)
    _busy: set[str] = PrivateAttr(default_factory=set)

    @override
    async def create_session(self) -> str:
        session_id = uuid.uuid4().hex
        self._histories[session_id] = Conversation()
        return session_id

    @override
    async def get_sessions(self) -> list[str]:
        return list(self._histories)

    @override
    async def has_session(self, session_id: str) -> bool:
        return session_id in self._histories

    @override
    async def delete_session(self, session_id: str) -> None:
        self._check(session_id)
        del self._histories[session_id]

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        self._check(session_id)
        history = self._histories[session_id]
        self._histories[session_id] = history.model_copy(update={"turns": [*history.turns, turn]})

    @override
    async def get_conversation(self, session_id: str) -> Conversation:
        self._check(session_id)
        return self._histories[session_id].model_copy(deep=True)

    @override
    async def set_conversation(self, session_id: str, conversation: Conversation) -> None:
        self._check(session_id)
        self._histories[session_id] = conversation.model_copy(deep=True)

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
        if session_id not in self._histories:
            msg = f"Session {session_id!r} not found"
            raise SessionNotFoundError(msg)
