"""Fakes and builders shared by the tests."""

import asyncio
import logging
from collections.abc import Awaitable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, override

import litellm
import pytest
from pydantic import ConfigDict, Field

import tool_samples
from buckwheat.agents.base import Agent
from buckwheat.agents.langchain_adapter.turn_completion_context import (
    TurnCompletionContext,
    bind_turn_completion_context,
)
from buckwheat.compactors.base import Compactor
from buckwheat.conversation import Compaction, Conversation
from buckwheat.harness import Harness
from buckwheat.message import Message, TextPart, ToolResultPart
from buckwheat.model import Completion, CompletionRequest, CompletionRunner, Model
from buckwheat.model.model_call import ModelCall
from buckwheat.model.model_call_ledger import ModelCallLedger
from buckwheat.model.spend import Spend
from buckwheat.session import Session
from buckwheat.session_stores.base import SessionStore
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool
from buckwheat.turn import Turn

FAKE_SPEND = Spend(input_tokens=10, output_tokens=5, cost_usd=0.25)
FAKE_TOKENS = (FAKE_SPEND.input_tokens, FAKE_SPEND.output_tokens)
SUMMARY_INSTRUCTIONS = (
    "You are compacting a conversation to save space. Write a summary that lets the "
    "conversation carry on as if nothing were lost. Keep every fact the user stated "
    "(names, numbers, preferences, decisions), open questions and the results of tool calls. "
    "If the text starts with an earlier summary, keep everything in it. "
    "Leave out small talk and repeated acknowledgements. Write plain text."
)
COMPACTOR_SETTINGS: dict[str, Any] = {
    "instructions": SUMMARY_INSTRUCTIONS,
    "threshold": 0.8,
    "keep_recent_turns": 1,
}
WORDS = " ".join(["word"] * 15)  # a message long enough to fill a small context window
SUMMARY_SPEND = Spend(input_tokens=1000, output_tokens=100, cost_usd=0.5)


SPENT = {"small": Spend(input_tokens=3, output_tokens=2, cost_usd=0.5)}


async def within[T](awaitable: Awaitable[T]) -> T:
    """Wait for something a test depends on, and fail after 5 seconds instead of hanging."""
    async with asyncio.timeout(5):
        return await awaitable


def tokens(spend: Spend) -> tuple[int, int]:
    """Get the tokens in and out of a spend."""
    return spend.input_tokens, spend.output_tokens


def without_ids(messages: list[Message]) -> list[Message]:
    """Blank the ids of the Messages, which are random, to compare what was said."""
    return [message.model_copy(update={"id": ""}) for message in messages]


def by_model(record: Turn | CompletionRunner) -> dict[str, Spend]:
    """Add up the model calls of a Turn or a runner by the model that answered."""
    totals: dict[str, Spend] = {}
    for call in record.model_calls:
        totals[call.model_id] = totals.get(call.model_id, Spend()) + call.spend
    return totals


def tokens_by_model(spend: Mapping[str, Spend]) -> dict[str, tuple[int, int]]:
    """Get the tokens of each model in the spend."""
    return {model_id: tokens(one) for model_id, one in spend.items()}


def costs(spend: Mapping[str, Spend]) -> dict[str, float | None]:
    """Get the cost of each model in the spend."""
    return {model_id: one.cost_usd for model_id, one in spend.items()}


def make_turn(text: str = "hi", cost_usd: float | None = 0.0) -> Turn:
    """Make a completed Turn whose response echoes the text."""
    return Turn(
        id=f"turn {text}",
        agent_name="helper",
        user_message=Message(id=f"user {text}", role="user", parts=[TextPart(text=text)]),
        response_messages=[
            Message(id=f"reply {text}", role="assistant", parts=[TextPart(text=f"re: {text}")])
        ],
        model_calls=[
            ModelCall(
                message_id=f"reply {text}",
                model_id="small",
                spend=Spend(input_tokens=1, output_tokens=2, cost_usd=cost_usd),
            )
        ],
    )


def said(message_id: str, role: str = "assistant") -> Message:
    """Make a reply, or a tool result if the role is `tool`, with the given id."""
    if role == "tool":
        result = ToolResultPart(tool_call_id="c1", text="5")
        return Message(id=message_id, role="tool", parts=[result])
    return Message(id=message_id, role="assistant", parts=[TextPart(text=message_id)])


def call_of(message_id: str, tokens_in: int, tokens_out: int = 1) -> ModelCall:
    """Make the model call that wrote a message, with the given tokens."""
    spend = Spend(input_tokens=tokens_in, output_tokens=tokens_out)
    return ModelCall(model_id="a", spend=spend, message_id=message_id)


def failed_turn(turn: Turn) -> Turn:
    """Make a Turn that failed: the given one without its response."""
    return turn.model_copy(update={"response_messages": []})


def ledger_of(completion_runner: CompletionRunner) -> ModelCallLedger:
    """Get the ledger inside a CompletionRunner: a fake Agent records spend without a call."""
    return completion_runner._model_call_ledger


def _reply(text: str, completion_runner: CompletionRunner, model: Model) -> list[Message]:
    """A reply that the requested Model answered, recorded in the spend ledger."""
    message = Message(role="assistant", parts=[TextPart(text=text)])
    model_id = model.litellm_id.rpartition("/")[-1]
    ledger_of(completion_runner).record(model_id, message.id, FAKE_SPEND)
    return [message]


class SlowWriteStore(InMemorySessionStore):
    """A SessionStore whose add_turn takes a moment, signalling when it starts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    writing: asyncio.Event = Field(default_factory=asyncio.Event)

    async def add_turn(self, session_id: str, turn: Turn) -> None:
        self.writing.set()
        await asyncio.sleep(0.05)
        await super().add_turn(session_id, turn)


class ReturningAgent(Agent):
    """An Agent that records the given spend, then returns whatever it was given."""

    response: Any
    spent: dict[str, Spend] = Field(default_factory=dict)

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        for model_id, spend in self.spent.items():
            ledger_of(completion_runner).record(model_id, "other", spend)
        return self.response  # type: ignore[no-any-return]


class EchoAgent(Agent):
    """An Agent that replies with the last user text prefixed by 'echo: '."""

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        return _reply(f"echo: {messages[-1].text}", completion_runner, model)


class ShoutAgent(Agent):
    """An Agent that replies with the last user text in upper case."""

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        return _reply(messages[-1].text.upper(), completion_runner, model)


@dataclass(frozen=True)
class Call:
    """One call received by a RecordingAgent."""

    model: Model
    messages: list[Message]
    tools: Mapping[str, Tool]


class TimeoutRaisingTool(Tool):
    """A Tool whose call raises a TimeoutError of its own, at once."""

    @property
    def description(self) -> str:
        return "Raises a timeout."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def _call(self, arguments: Mapping[str, Any]) -> str:
        msg = "its own"
        raise TimeoutError(msg)


class RecordingAgent(Agent):
    """An Agent that echoes and records the Model and the messages it was given."""

    calls: list[Call] = Field(default_factory=list)

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        self.calls.append(Call(model=model, messages=messages, tools=tools))
        return _reply(f"echo: {messages[-1].text}", completion_runner, model)


class FailingAgent(Agent):
    """An Agent that records the given spend in the ledger, then always raises the given error."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    error: Exception
    spent: dict[str, Spend] = Field(default_factory=dict)

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        for model_id, spend in self.spent.items():
            ledger_of(completion_runner).record(model_id, "other", spend)
        raise self.error


class FailsOnceAgent(Agent):
    """An Agent that fails its first run and echoes afterwards."""

    failures: list[bool] = Field(default_factory=list)

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        if not self.failures:
            self.failures.append(True)
            msg = "bug"
            raise RuntimeError(msg)
        return _reply(f"echo: {messages[-1].text}", completion_runner, model)


class BlockingAgent(Agent):
    """An Agent that records the given spend, then waits until released, signalling each run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spent: dict[str, Spend] = Field(default_factory=dict)
    started: asyncio.Queue[None] = Field(default_factory=asyncio.Queue)
    release: asyncio.Event = Field(default_factory=asyncio.Event)

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        for model_id, spend in self.spent.items():
            ledger_of(completion_runner).record(model_id, "other", spend)
        self.started.put_nowait(None)
        await self.release.wait()
        return _reply(f"echo: {messages[-1].text}", completion_runner, model)


class FailingWriteStore(InMemorySessionStore):
    """A SessionStore that cannot write a Turn: `add_turn` raises the given error."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        raise self._error


class FakeCompactor(Compactor):
    """A Compactor that, from `after_turns` Turns on, keeps a summary and the last `keep` Turns.

    Compaction count as one of the Turns. It records its calls and one spend of its own, and may
    be told to fail.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    after_turns: int = 4
    keep: int = 2
    summary_text: str = "SUMMARY"
    error: BaseException | None = None
    trigger_error: Exception | None = None
    calls: list[tuple[int | None, Conversation, int | None]] = Field(default_factory=list)
    compacted_with: list[Model] = Field(default_factory=list)

    def should_compact(self, conversation: Conversation, *, context_window: int | None) -> bool:
        self.calls.append((context_window, conversation, conversation.context_size))
        if self.trigger_error is not None:
            raise self.trigger_error
        return len(conversation.turns) + (conversation.compaction is not None) >= self.after_turns

    async def compact(
        self, conversation: Conversation, *, completion_runner: CompletionRunner, model: Model
    ) -> Conversation:
        self.compacted_with.append(model)
        ledger_of(completion_runner).record("summarizer", "summary", SUMMARY_SPEND)
        if self.error is not None:
            raise self.error
        replaced = Conversation(
            compaction=conversation.compaction, turns=conversation.turns[: -self.keep]
        )
        summary = Message(role="user", parts=[TextPart(text=self.summary_text)])
        compaction = Compaction(summary=summary, spend=replaced.spend)
        return Conversation(compaction=compaction, turns=conversation.turns[-self.keep :])


WINDOWED_SMALL = Model(litellm_id="test/small", context_window=100)
WINDOWED_LARGE = Model(litellm_id="test/large", context_window=200)
SMALL = Model(litellm_id="test/small")
LARGE = Model(litellm_id="test/large", litellm_params={"temperature": 0.2})
HELPER = EchoAgent(instructions="Be brief.", name="helper", model=SMALL)


async def run_completion(
    completion_runner: CompletionRunner, request: CompletionRequest, method: str
) -> Completion:
    """Make the request with the runner's `run` or `arun`, as the `method` fixture says."""
    if method == "run":
        return completion_runner.run(request)
    return await completion_runner.arun(request)


def only(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    """Get the one record that the test expects to have been logged."""
    [record] = caplog.records
    return record


def logged(records: Sequence[logging.LogRecord], event: str) -> list[logging.LogRecord]:
    """Get the records of an event, in order, so that a doubled event shows."""
    return [record for record in records if record.getMessage() == event]


def cause_name(record: logging.LogRecord) -> str:
    """Get the class of what went wrong in a record's error: its cause, or itself if it has none."""
    assert record.exc_info is not None
    error = record.exc_info[1]
    assert error is not None
    return type(error if error.__cause__ is None else error.__cause__).__name__


def make_harness(*, store: SessionStore | None = None) -> Harness:
    """Make a Harness, with an in-memory SessionStore unless one is given."""
    return Harness(InMemorySessionStore() if store is None else store)


class AgentSession:
    """A Session with the Agent that runs its Turns, so a test can write `run_turn(text)`."""

    def __init__(self, agent: Agent, session: Session) -> None:
        self._agent = agent
        self._session = session

    @property
    def id(self) -> str:
        """The id of the Session."""
        return self._session.id

    async def run_turn(
        self,
        prompt: str,
        model: Model | None = None,
        model_params: Mapping[str, Any] | None = None,
        tools: Sequence[Tool] | None = None,
    ) -> Turn:
        """Run a Turn with the Agent."""
        return await self._session.run_turn(self._agent, prompt, model, model_params, tools)

    async def get_messages(self) -> list[Message]:
        """Get what was said in the Session."""
        return await self._session.get_messages()

    async def get_spend(self) -> Spend:
        """Get the spend of the whole Session."""
        return await self._session.get_spend()

    async def get_conversation(self) -> Conversation:
        """Get the stored Conversation, with its failed Turns, which no public method shows."""
        return await self._session._stored_session.get_conversation()


async def start_session(harness: Harness, agent: Agent) -> AgentSession:
    """Create a Session in the Harness that runs its Turns with the Agent."""
    return AgentSession(agent, await harness.create_session())


async def reopen_session(harness: Harness, session_id: str, agent: Agent) -> AgentSession:
    """Get a Session from the Harness that runs its Turns with the Agent."""
    return AgentSession(agent, await harness.get_session(session_id))


async def make_session(
    agent: Agent = HELPER,
    *,
    store: SessionStore | None = None,
    compactor: Compactor | None = None,
) -> AgentSession:
    """Create a Session of the Agent in a new Harness; the Agent echoes unless given another.

    The Agent gets the compaction, if one is given.
    """
    agent = agent if compactor is None else agent.model_copy(update={"compactor": compactor})
    return await start_session(make_harness(store=store), agent)


def litellm_tool_call(
    tool_call_id: str | None, name: str | None, arguments: str | None
) -> SimpleNamespace:
    """Make a tool call shaped like LiteLLM's; the fields may be malformed (None) on purpose."""
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(id=tool_call_id, function=function)


def litellm_response(
    text: Any = "ok",
    prompt_tokens: int = 7,
    completion_tokens: int = 3,
    usage: Any = None,
    tool_calls: list[SimpleNamespace] | None = None,
    responded_model: str | None = None,
    response_cost: float | None = None,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    """Make a reply shaped like LiteLLM's, with the given text, tool calls and token counts.

    Like a real reply it always has `model` (None when not given), a `finish_reason` ("stop" when
    not given, as LiteLLM sets it) and `hidden_params`, which always holds `response_cost` (None
    when LiteLLM cannot price the call).
    """
    hidden_params: dict[str, Any] = {"response_cost": response_cost}
    usage = usage or SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text, tool_calls=tool_calls), finish_reason=finish_reason
    )
    return SimpleNamespace(
        choices=[choice],
        usage=usage,
        model=responded_model,
        hidden_params=hidden_params,
    )


def fake_litellm(
    monkeypatch: pytest.MonkeyPatch, *replies: SimpleNamespace
) -> list[dict[str, Any]]:
    """Replace LiteLLM's completion with the given replies; return the requests it receives.

    With no replies it gives one default reply. A call after the last reply fails.
    """
    requests: list[dict[str, Any]] = []
    remaining = list(replies) or [litellm_response()]

    def completion(**kwargs: Any) -> SimpleNamespace:
        requests.append(kwargs)
        if not remaining:
            msg = "More calls than scripted replies"
            raise AssertionError(msg)
        return remaining.pop(0)

    async def acompletion(**kwargs: Any) -> SimpleNamespace:
        return completion(**kwargs)

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return requests


def python_tool(name: str, **fields: Any) -> Tool:
    """Make a `PythonTool` that runs a function of `tool_samples`."""
    return PythonTool(function=getattr(tool_samples, name), **fields)


@contextmanager
def in_turn(completion_runner: CompletionRunner, instructions: str = "Be brief.") -> Iterator[None]:
    """Make the calls of a chat model within the block belong to a Turn with this runner."""
    with bind_turn_completion_context(TurnCompletionContext(completion_runner, instructions)):
        yield
