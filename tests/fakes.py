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
from agent.agents.base import Agent, AgentResult
from agent.cost import Cost
from agent.exceptions import ConfigError
from agent.manager import SessionManager
from agent.memory.base import Memory
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.model import Model
from agent.session import Session
from agent.turn import Turn
from agent.usage import Usage

FAKE_USAGE = Usage(input_tokens=10, output_tokens=5)
UNKNOWN_COST = Cost(input_usd=None, output_usd=None)


def make_turn(text: str = "hi", cost: Cost | None = None) -> Turn:
    """A completed Turn whose response echoes the text."""
    return Turn(
        model_name="small",
        user_message=Message(role="user", parts=[TextPart(text=text)]),
        response_messages=[Message(role="assistant", parts=[TextPart(text=f"re: {text}")])],
        usage=Usage(input_tokens=1, output_tokens=2),
        cost=Cost() if cost is None else cost,
    )


def _reply(text: str, usage: Usage = FAKE_USAGE) -> AgentResult:
    message = Message(role="assistant", parts=[TextPart(text=text)])
    return AgentResult(response_messages=[message], usage=usage)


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

    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        return _reply(f"echo: {history[-1].text}")


class CachedAgent(Agent):
    """An Agent whose Usage says 400 of its 1000 input tokens came from the prompt cache."""

    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        return _reply("cached", Usage(input_tokens=1000, cache_read_input_tokens=400))


class ShoutAgent(Agent):
    """An Agent that replies with the last user text in upper case."""

    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        return _reply(history[-1].text.upper())


@dataclass(frozen=True)
class Call:
    """One call received by a RecordingAgent."""

    model: Model
    history: list[Message]


class RecordingAgent(Agent):
    """An Agent that echoes and records the Model and the history it was given."""

    calls: list[Call] = Field(default_factory=list)

    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        self.calls.append(Call(model=model, history=history))
        return _reply(f"echo: {history[-1].text}")


class FailingAgent(Agent):
    """An Agent that always raises the given error."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    error: Exception

    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        raise self.error


class FailsOnceAgent(Agent):
    """An Agent that fails its first run and echoes afterwards."""

    failures: list[bool] = Field(default_factory=list)

    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        if not self.failures:
            self.failures.append(True)
            msg = "bug"
            raise RuntimeError(msg)
        return _reply(f"echo: {history[-1].text}")


class BlockingAgent(Agent):
    """An Agent that waits until released, signalling each time a run starts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    started: asyncio.Queue[None] = Field(default_factory=asyncio.Queue)
    release: asyncio.Event = Field(default_factory=asyncio.Event)

    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        self.started.put_nowait(None)
        await self.release.wait()
        return _reply(f"echo: {history[-1].text}")


HELPER = EchoAgent(instructions="Be brief.", model_name="small")
SMALL = Model(litellm_model_id="test/small")
LARGE = Model(litellm_model_id="test/large", litellm_params={"temperature": 0.2})
PRICED = Model(
    litellm_model_id="test/priced",
    litellm_params={"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
)
DEAR = Model(
    litellm_model_id="test/dear",
    litellm_params={"input_cost_per_token": 1e-5, "output_cost_per_token": 2e-5},
)
MODELS = {"small": SMALL, "large": LARGE, "priced": PRICED, "dear": DEAR}


def make_manager(
    agent: Agent = HELPER,
    *,
    models: Mapping[str, Model] = MODELS,
    memory: Memory | None = None,
) -> SessionManager:
    """A SessionManager with one Agent, named `helper`."""
    return SessionManager({"helper": agent}, models, InMemoryMemory() if memory is None else memory)


async def make_session() -> Session:
    """A new Session of the `helper` Agent in a SessionManager whose Agent echoes."""
    return await make_manager().create_session("helper")


def make_failing_manager(error: Exception) -> SessionManager:
    agent = FailingAgent(instructions="Be brief.", model_name="small", error=error)
    return make_manager(agent)


def litellm_reply(
    text: str | None = "ok", prompt_tokens: int = 7, completion_tokens: int = 3, usage: Any = None
) -> SimpleNamespace:
    """A reply shaped like LiteLLM's, with the given text and token counts."""
    usage = usage or SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, prompt_tokens_details=None
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=usage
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
