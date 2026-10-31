"""Fakes used by the tests."""

import asyncio
from dataclasses import dataclass, field

from agent.agent import Agent
from agent.frameworks.base import FrameworkResult
from agent.messages import Message, TextPart
from agent.usage import Usage


class EchoFramework:
    """A Framework that replies with the last user text prefixed by 'echo: '."""

    async def run(self, agent: Agent, model: str, history: list[Message]) -> FrameworkResult:
        """Echo the text of the last Message.

        Args:
            agent: The Agent to run (unused).
            model: The Model name (unused).
            history: All Messages so far, ending with the new user Message.

        Returns:
            A single assistant Message and a fixed Usage.
        """
        text = history[-1].parts[0].text
        reply = Message(role="assistant", parts=[TextPart(text=f"echo: {text}")])
        return FrameworkResult(response=[reply], usage=Usage(input_tokens=10, output_tokens=5))


class ShoutFramework:
    """A Framework that replies with the last user text in upper case."""

    async def run(self, agent: Agent, model: str, history: list[Message]) -> FrameworkResult:
        """Shout the text of the last Message.

        Args:
            agent: The Agent to run (unused).
            model: The Model name (unused).
            history: All Messages so far, ending with the new user Message.

        Returns:
            A single assistant Message and a fixed Usage.
        """
        reply = Message(role="assistant", parts=[TextPart(text=history[-1].parts[0].text.upper())])
        return FrameworkResult(response=[reply], usage=Usage(input_tokens=10, output_tokens=5))


@dataclass(frozen=True)
class Call:
    """One call received by a RecordingFramework."""

    agent: Agent
    model: str
    history: list[Message]


@dataclass
class RecordingFramework:
    """A Framework that echoes like EchoFramework and records what it was given."""

    calls: list[Call] = field(default_factory=list)

    async def run(self, agent: Agent, model: str, history: list[Message]) -> FrameworkResult:
        """Record the call, then echo.

        Args:
            agent: The Agent to run.
            model: The Model name.
            history: All Messages so far, ending with the new user Message.

        Returns:
            The echo result.
        """
        self.calls.append(Call(agent=agent, model=model, history=history))
        return await EchoFramework().run(agent, model, history)


@dataclass(frozen=True)
class FailingFramework:
    """A Framework that always raises the given error."""

    error: Exception

    async def run(self, agent: Agent, model: str, history: list[Message]) -> FrameworkResult:
        """Raise the configured error.

        Args:
            agent: The Agent to run (unused).
            model: The Model name (unused).
            history: All Messages so far (unused).

        Raises:
            Exception: Always, the configured error.
        """
        raise self.error


@dataclass
class BlockingFramework:
    """A Framework that waits until released, signalling each time a run starts."""

    started: asyncio.Queue[None] = field(default_factory=asyncio.Queue)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def run(self, agent: Agent, model: str, history: list[Message]) -> FrameworkResult:
        """Signal the start, wait for release, then echo.

        Args:
            agent: The Agent to run.
            model: The Model name.
            history: All Messages so far, ending with the new user Message.

        Returns:
            The echo result.
        """
        self.started.put_nowait(None)
        await self.release.wait()
        return await EchoFramework().run(agent, model, history)
