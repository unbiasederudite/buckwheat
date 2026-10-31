"""The contract every Framework adapter fulfils."""

from dataclasses import dataclass
from typing import Protocol

from agent.agent import Agent
from agent.messages import Message
from agent.registry import Registry
from agent.usage import Usage


@dataclass(frozen=True)
class FrameworkResult:
    """What a Framework produced for a Turn.

    Attributes:
        response: The Messages produced in response.
        usage: Tokens consumed.
    """

    response: list[Message]
    usage: Usage


class Framework(Protocol):
    """Executes a Turn over a neutral history."""

    async def run(self, agent: Agent, model: str, history: list[Message]) -> FrameworkResult:
        """Produce the Messages that respond to the last Message in the history.

        Args:
            agent: The Agent to run.
            model: Name of the Model to use.
            history: All Messages so far, ending with the new user Message.

        Returns:
            The response Messages and the Usage.
        """
        ...


framework_registry = Registry[Framework]("framework", package="agent.frameworks")
