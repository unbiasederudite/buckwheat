"""Agents, run by the framework of their plugin."""

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import Field

from agent.exceptions import AgentFailedError
from agent.ledger import SpendLedger
from agent.messages import Message
from agent.model import Model
from agent.plugin import Plugin
from agent.tools.base import Tool


class Agent(Plugin):
    """A bundle of instructions and a Model choice, run by the framework of its plugin.

    Attributes:
        instructions: What the Agent is told to do.
        model_name: Name of the Model the Agent normally uses.
        model_params: Extra arguments for the Model's calls; they win over the Model's own.
        tool_names: Names of the configured Tools the Agent may use.
        max_model_calls: The most model calls the Agent may make in one Turn, not counting the
            summary of a compaction; no limit if omitted.
    """

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "agent.agents"

    instructions: str
    model_name: str
    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    tool_names: list[str] = Field(default_factory=list)
    max_model_calls: int | None = Field(default=None, gt=0, strict=True)

    async def run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool] | None = None,
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        """Run the Agent once.

        Args:
            model: The Model for the Turn.
            history: All Messages so far, ending with the new user Message.
            tools: The Tools the Agent may call during the run, by name; none if omitted.
            spend_ledger: Where every model call of the run records its tokens and cost.

        Returns:
            The response Messages.

        Raises:
            AgentFailedError: If the run fails.
        """
        response_messages = await self._run(
            model.with_params(self.model_params), history, tools or {}, spend_ledger=spend_ledger
        )
        if not (
            isinstance(response_messages, list)
            and all(isinstance(message, Message) for message in response_messages)
        ):
            msg = "Cannot run agent: it did not return a list of Messages"
            raise AgentFailedError(msg)
        return response_messages

    @abstractmethod
    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        """Run the Agent on its framework.

        Args:
            model: The Model with the Agent's parameters already merged in.
            history: All Messages so far, ending with the new user Message.
            tools: The Tools the Agent may call during the run, by name.
            spend_ledger: Where every model call of the run records its tokens and cost.

        Returns:
            The response Messages.

        Raises:
            AgentFailedError: If the run fails.
        """
