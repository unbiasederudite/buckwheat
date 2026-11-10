"""Fakes and builders shared by the tests."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import ConfigDict, Field

import sample_library
from agent.agents.base import Agent
from agent.cost import Cost
from agent.exceptions import ConfigError
from agent.ledger import SpendLedger
from agent.manager import SessionManager
from agent.memory.base import Memory
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.model import Model
from agent.session import Session
from agent.spend import Spend
from agent.tools.base import Tool
from agent.turn import Turn
from agent.usage import Usage

FAKE_USAGE = Usage(input_tokens=10, output_tokens=5)
FAKE_COST = Cost(usd=0.25)
UNKNOWN_COST = Cost(usd=None)


def usages(spend: Mapping[str, Spend]) -> dict[str, Usage]:
    """The tokens of each model in the spend."""
    return {model_id: one.usage for model_id, one in spend.items()}


def costs(spend: Mapping[str, Spend]) -> dict[str, Cost]:
    """The cost of each model in the spend."""
    return {model_id: one.cost for model_id, one in spend.items()}


def make_turn(text: str = "hi", cost: Cost | None = None) -> Turn:
    """A completed Turn whose response echoes the text."""
    return Turn(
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


class SettingReaderMemory(InMemoryMemory):
    """A Memory that records a library setting at the moment its startup check runs."""

    seen: list[bool] = Field(default_factory=list)

    def check_setup(self) -> None:
        self.seen.append(sample_library.verbose)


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
    """An Agent that waits until released, signalling each time a run starts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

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
        self.started.put_nowait(None)
        await self.release.wait()
        return _reply(f"echo: {history[-1].text}", model, spend_ledger)


HELPER = EchoAgent(instructions="Be brief.", model_name="small")
SMALL = Model(litellm_model_id="test/small")
LARGE = Model(litellm_model_id="test/large", litellm_params={"temperature": 0.2})
MODELS = {"small": SMALL, "large": LARGE}


def make_manager(
    agent: Agent = HELPER,
    *,
    models: Mapping[str, Model] = MODELS,
    tools: Mapping[str, Tool] | None = None,
    memory: Memory | None = None,
) -> SessionManager:
    """A SessionManager with one Agent, named `helper`."""
    return SessionManager(
        {"helper": agent},
        models,
        {} if tools is None else tools,
        InMemoryMemory() if memory is None else memory,
    )


async def make_session() -> Session:
    """A new Session of the `helper` Agent in a SessionManager whose Agent echoes."""
    return await make_manager().create_session("helper")


def make_failing_manager(error: Exception, spent: dict[str, Spend] | None = None) -> SessionManager:
    """A SessionManager whose Agent records the spend, if any, and then fails with the error."""
    agent = FailingAgent(
        instructions="Be brief.", model_name="small", error=error, spent=spent or {}
    )
    return make_manager(agent)


def litellm_tool_call(
    tool_call_id: str | None, name: str | None, arguments: str | None
) -> SimpleNamespace:
    """A tool call shaped like LiteLLM's; the fields may be malformed (None) on purpose."""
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
) -> SimpleNamespace:
    """A reply shaped like LiteLLM's, with the given text, tool calls and token counts.

    Like a real reply it always has `model` (None when not given) and `hidden_params`, which
    always holds `response_cost` (None when LiteLLM cannot price the call).
    """
    hidden_params: dict[str, Any] = {"response_cost": response_cost}
    usage = usage or SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, prompt_tokens_details=None
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=tool_calls))],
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
