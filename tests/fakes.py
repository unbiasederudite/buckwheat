"""Fakes and builders shared by the tests."""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, override

import litellm
import pytest
from pydantic import ConfigDict, Field

from buckwheat.agents.base import Agent
from buckwheat.compactors.base import Compactor
from buckwheat.conversation import Compaction, Conversation
from buckwheat.exceptions import ConfigError
from buckwheat.harness import Harness
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRunner, Model
from buckwheat.model.model_call import ModelCall
from buckwheat.model.model_call_ledger import ModelCallLedger
from buckwheat.model.spend import Spend
from buckwheat.session import Session
from buckwheat.session_stores.base import SessionStore
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.base import Tool
from buckwheat.turn import Turn

FAKE_TOKENS = (10, 5)  # in and out
FAKE_COST_USD = 0.25
FAKE_SPEND = Spend(input_tokens=10, output_tokens=5, cost_usd=FAKE_COST_USD)
SUMMARY_INSTRUCTIONS = (
    "You are compacting a conversation to save space. Write a summary that lets the "
    "conversation carry on as if nothing were lost. Keep every fact the user stated "
    "(names, numbers, preferences, decisions), open questions and the results of tool calls. "
    "If the text starts with an earlier summary, keep everything in it. "
    "Leave out small talk and repeated acknowledgements. Write plain text."
)
SUMMARY_TOKENS = (1000, 100)  # in and out
SUMMARY_COST_USD = 0.5
SUMMARY_SPEND = Spend(input_tokens=1000, output_tokens=100, cost_usd=SUMMARY_COST_USD)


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


def usages(spend: Mapping[str, Spend]) -> dict[str, tuple[int, int]]:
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
                model_id="test/small",
                spend=Spend(input_tokens=1, output_tokens=2, cost_usd=cost_usd),
            )
        ],
    )


def ledger_of(completion_runner: CompletionRunner) -> ModelCallLedger:
    """Get the ledger inside a CompletionRunner: a fake Agent records spend without a call."""
    return completion_runner._model_call_ledger


def _reply(text: str, completion_runner: CompletionRunner, model: Model) -> list[Message]:
    """A reply that the requested Model answered, recorded in the spend ledger."""
    ledger_of(completion_runner).record(model.litellm_id, "reply", FAKE_SPEND)
    message = Message(id="reply", role="assistant", parts=[TextPart(text=text)])
    return [message]


class BrokenSetupStore(InMemorySessionStore):
    """A SessionStore whose startup check always fails."""

    def check_setup(self) -> None:
        msg = "no disk"
        raise ConfigError(msg)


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


class SilentAgent(Agent):
    """An Agent that replies 'silent' without calling any model."""

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        return [Message(role="assistant", parts=[TextPart(text="silent")])]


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


class AnsweredByAgent(Agent):
    """An Agent whose run reports the given spend by answering model id."""

    answered: dict[str, Spend]

    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        for model_id, spend in self.answered.items():
            ledger_of(completion_runner).record(model_id, "other", spend)
        message = Message(role="assistant", parts=[TextPart(text="ok")])
        return [message]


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

    async def _compact(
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


class DropCompactor(Compactor):
    """A Compactor that makes no model call and keeps only the last Turn."""

    def should_compact(self, conversation: Conversation, *, context_window: int | None) -> bool:
        return len(conversation.turns) > 1

    async def _compact(
        self, conversation: Conversation, *, completion_runner: CompletionRunner, model: Model
    ) -> Conversation:
        return Conversation(turns=conversation.turns[-1:])


class BrokenSetupCompactor(FakeCompactor):
    """A Compactor whose startup check always fails."""

    def check_setup(self) -> None:
        msg = "no model"
        raise ConfigError(msg)


SMALL = Model(litellm_id="test/small")
LARGE = Model(litellm_id="test/large", litellm_params={"temperature": 0.2})
HELPER = EchoAgent(instructions="Be brief.", name="helper", model=SMALL)


def cause_name(record: logging.LogRecord) -> str:
    """Get the class of what went wrong in a record's error: its cause, or itself if it has none."""
    assert record.exc_info is not None
    error = record.exc_info[1]
    assert error is not None
    return type(error if error.__cause__ is None else error.__cause__).__name__


def make_harness(agent: Agent = HELPER, *, store: SessionStore | None = None) -> Harness:
    """Make a Harness with one Agent."""
    return Harness([agent], InMemorySessionStore() if store is None else store)


class AgentSession(Session):
    """A Session that runs its Turns with one Agent, so a test can write `run_turn(text)`."""

    def __init__(self, agent: Agent, session: Session) -> None:
        super().__init__(session._stored_session)
        self._agent = agent

    @override
    async def run_turn(  # type: ignore[override]
        self, prompt: str, model: Model | None = None, tools: Sequence[Tool] | None = None
    ) -> Turn:
        return await super().run_turn(self._agent, prompt, model, tools)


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
    return await start_session(make_harness(agent, store=store), agent)


async def make_failing_session(
    error: Exception, spent: dict[str, Spend] | None = None
) -> AgentSession:
    """Make a Session whose Agent records any given spend and then fails with the error."""
    agent = FailingAgent(
        name="helper", instructions="Be brief.", model=SMALL, error=error, spent=spent or {}
    )
    return await make_session(agent)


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
    """Replace LiteLLM's completion with the given replies; return the requests it receives."""
    requests: list[dict[str, Any]] = []
    remaining = list(replies) or [litellm_response()]

    def completion(**kwargs: Any) -> SimpleNamespace:
        requests.append(kwargs)
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    async def acompletion(**kwargs: Any) -> SimpleNamespace:
        return completion(**kwargs)

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return requests


def python_tool(name: str, **fields: object) -> Tool:
    """Make a `python` Tool that runs a function of `tool_samples`."""
    return Tool.registry.build({"type": "python", "function": f"tool_samples:{name}", **fields})
