"""Fakes and builders shared by the tests."""

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import ConfigDict, Field

from buckwheat.agents.base import Agent
from buckwheat.compaction.base import Compaction
from buckwheat.cost import Cost
from buckwheat.exceptions import ConfigError
from buckwheat.ledger import SpendLedger
from buckwheat.manager import SessionManager
from buckwheat.memory.base import Memory
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.messages import Message, TextPart
from buckwheat.model import Model
from buckwheat.session import Session
from buckwheat.spend import Spend
from buckwheat.tools.base import Tool
from buckwheat.turn import Turn
from buckwheat.usage import Usage

FAKE_USAGE = Usage(input_tokens=10, output_tokens=5)
FAKE_COST = Cost(usd=0.25)
UNKNOWN_COST = Cost(usd=None)
SUMMARY_INSTRUCTIONS = (
    "You are compacting a conversation to save space. Write a summary that lets the "
    "conversation carry on as if nothing were lost. Keep every fact the user stated "
    "(names, numbers, preferences, decisions), open questions and the results of tool calls. "
    "If the text starts with an earlier summary, keep everything in it. "
    "Leave out small talk and repeated acknowledgements. Write plain text."
)
SUMMARY_USAGE = Usage(input_tokens=1000, output_tokens=100)
SUMMARY_COST = Cost(usd=0.5)


def usages(spend: Mapping[str, Spend]) -> dict[str, Usage]:
    """Get the tokens of each model in the spend."""
    return {model_id: one.usage for model_id, one in spend.items()}


def costs(spend: Mapping[str, Spend]) -> dict[str, Cost]:
    """Get the cost of each model in the spend."""
    return {model_id: one.cost for model_id, one in spend.items()}


def make_turn(text: str = "hi", cost: Cost | None = None) -> Turn:
    """Make a completed Turn whose response echoes the text."""
    return Turn(
        turn_id=f"turn {text}",
        requested_model_id="test/small",
        user_message=Message(role="user", parts=[TextPart(text=text)]),
        response_messages=[Message(role="assistant", parts=[TextPart(text=f"re: {text}")])],
        spend={
            "test/small": Spend(
                usage=Usage(input_tokens=1, output_tokens=2), cost=Cost() if cost is None else cost
            )
        },
    )


def _reply(text: str, model: Model, spend_ledger: SpendLedger) -> list[Message]:
    """A reply that the requested Model answered, recorded in the spend ledger."""
    spend_ledger.record(model.litellm_model_id, Spend(usage=FAKE_USAGE, cost=FAKE_COST))
    message = Message(role="assistant", parts=[TextPart(text=text)])
    return [message]


class BrokenSetupMemory(InMemoryMemory):
    """A Memory whose startup check always fails."""

    def check_setup(self) -> None:
        msg = "no disk"
        raise ConfigError(msg)


class SlowWriteMemory(InMemoryMemory):
    """A Memory whose add_turn takes a moment, signalling when it starts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    writing: asyncio.Event = Field(default_factory=asyncio.Event)

    async def add_turn(self, session_id: str, turn: Turn) -> None:
        self.writing.set()
        await asyncio.sleep(0.05)
        await super().add_turn(session_id, turn)


class ReturningAgent(Agent):
    """An Agent that returns whatever it was given, even what is no list of Messages."""

    response: Any

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        return self.response  # type: ignore[no-any-return]


class EchoAgent(Agent):
    """An Agent that replies with the last user text prefixed by 'echo: '."""

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        return _reply(f"echo: {history[-1].text}", model, spend_ledger)


class SilentAgent(Agent):
    """An Agent that replies 'silent' without calling any model."""

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        return [Message(role="assistant", parts=[TextPart(text="silent")])]


class ShoutAgent(Agent):
    """An Agent that replies with the last user text in upper case."""

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        return _reply(history[-1].text.upper(), model, spend_ledger)


@dataclass(frozen=True)
class Call:
    """One call received by a RecordingAgent."""

    model: Model
    history: list[Message]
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
    """An Agent that echoes and records the Model and the history it was given."""

    calls: list[Call] = Field(default_factory=list)

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        self.calls.append(Call(model=model, history=history, tools=tools))
        return _reply(f"echo: {history[-1].text}", model, spend_ledger)


class AnsweredByAgent(Agent):
    """An Agent whose run reports the given spend by answering model id."""

    answered: dict[str, Spend]

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        for model_id, spend in self.answered.items():
            spend_ledger.record(model_id, spend)
        message = Message(role="assistant", parts=[TextPart(text="ok")])
        return [message]


class FailingAgent(Agent):
    """An Agent that records the given spend in the ledger, then always raises the given error."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    error: Exception
    spent: dict[str, Spend] = Field(default_factory=dict)

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        for model_id, spend in self.spent.items():
            spend_ledger.record(model_id, spend)
        raise self.error


class FailsOnceAgent(Agent):
    """An Agent that fails its first run and echoes afterwards."""

    failures: list[bool] = Field(default_factory=list)

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        if not self.failures:
            self.failures.append(True)
            msg = "bug"
            raise RuntimeError(msg)
        return _reply(f"echo: {history[-1].text}", model, spend_ledger)


class BlockingAgent(Agent):
    """An Agent that records the given spend, then waits until released, signalling each run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spent: dict[str, Spend] = Field(default_factory=dict)
    started: asyncio.Queue[None] = Field(default_factory=asyncio.Queue)
    release: asyncio.Event = Field(default_factory=asyncio.Event)

    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        for model_id, spend in self.spent.items():
            spend_ledger.record(model_id, spend)
        self.started.put_nowait(None)
        await self.release.wait()
        return _reply(f"echo: {history[-1].text}", model, spend_ledger)


class FakeCompaction(Compaction):
    """A Compaction that, from `after_turns` Turns on, keeps a summary and the last `keep` Turns.

    It records its calls and one spend of its own, and may be told to fail.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    after_turns: int = 4
    keep: int = 2
    summary_text: str = "SUMMARY"
    error: Exception | None = None
    trigger_error: Exception | None = None
    calls: list[tuple[int | None, list[Turn], int | None]] = Field(default_factory=list)
    compacted_with: list[Model] = Field(default_factory=list)

    def should_compact(
        self, turns: list[Turn], *, context_tokens: int | None, context_window: int | None
    ) -> bool:
        self.calls.append((context_window, turns, context_tokens))
        if self.trigger_error is not None:
            raise self.trigger_error
        return len(turns) >= self.after_turns

    async def compact(
        self,
        turns: list[Turn],
        *,
        model: Model,
        spend_ledger: SpendLedger,
    ) -> list[Turn]:
        self.compacted_with.append(model)
        spend_ledger.record("summarizer", Spend(usage=SUMMARY_USAGE, cost=SUMMARY_COST))
        if self.error is not None:
            raise self.error
        summary = make_turn(self.summary_text)
        return [summary.model_copy(update={"response_messages": []}), *turns[-self.keep :]]


class DropCompaction(Compaction):
    """A Compaction that makes no model call and keeps only the last Turn."""

    def should_compact(
        self, turns: list[Turn], *, context_tokens: int | None, context_window: int | None
    ) -> bool:
        return len(turns) > 1

    async def compact(
        self,
        turns: list[Turn],
        *,
        model: Model,
        spend_ledger: SpendLedger,
    ) -> list[Turn]:
        return turns[-1:]


HELPER = EchoAgent(instructions="Be brief.", model_name="small")
SMALL = Model(litellm_model_id="test/small")
LARGE = Model(litellm_model_id="test/large", litellm_params={"temperature": 0.2})
MODELS = {"small": SMALL, "large": LARGE}


def cause_name(record: logging.LogRecord) -> str:
    """Get the class of what went wrong in a record's error: its cause, or itself if it has none."""
    assert record.exc_info is not None
    error = record.exc_info[1]
    assert error is not None
    return type(error if error.__cause__ is None else error.__cause__).__name__


def make_manager(
    agent: Agent = HELPER,
    *,
    models: Mapping[str, Model] = MODELS,
    tools: Mapping[str, Tool] | None = None,
    memory: Memory | None = None,
    compaction: Compaction | None = None,
    max_user_message_chars: int | None = None,
) -> SessionManager:
    """Make a SessionManager with one Agent, named `helper`."""
    return SessionManager(
        {"helper": agent},
        models,
        {} if tools is None else tools,
        InMemoryMemory() if memory is None else memory,
        compaction,
        max_user_message_chars=max_user_message_chars,
    )


async def make_session() -> Session:
    """Create a Session of the `helper` Agent in a SessionManager whose Agent echoes."""
    return await make_manager().create_session("helper")


def make_failing_manager(error: Exception, spent: dict[str, Spend] | None = None) -> SessionManager:
    """Make a SessionManager whose Agent records any given spend and then fails with the error."""
    agent = FailingAgent(
        instructions="Be brief.", model_name="small", error=error, spent=spent or {}
    )
    return make_manager(agent)


def litellm_tool_call(
    tool_call_id: str | None, name: str | None, arguments: str | None
) -> SimpleNamespace:
    """Make a tool call shaped like LiteLLM's; the fields may be malformed (None) on purpose."""
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(id=tool_call_id, function=function)


def litellm_reply(
    text: Any = "ok",
    prompt_tokens: int = 7,
    completion_tokens: int = 3,
    usage: Any = None,
    tool_calls: list[SimpleNamespace] | None = None,
    answered_model: str | None = None,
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
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, prompt_tokens_details=None
    )
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text, tool_calls=tool_calls), finish_reason=finish_reason
    )
    return SimpleNamespace(
        choices=[choice],
        usage=usage,
        model=answered_model,
        hidden_params=hidden_params,
    )


def fake_litellm(
    monkeypatch: pytest.MonkeyPatch, *replies: SimpleNamespace
) -> list[dict[str, Any]]:
    """Replace LiteLLM's completion with the given replies; return the requests it receives."""
    requests: list[dict[str, Any]] = []
    remaining = list(replies) or [litellm_reply()]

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
    return Tool.build_plugin({"type": "python", "path": f"tool_samples:{name}", **fields})
