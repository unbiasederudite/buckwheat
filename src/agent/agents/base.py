"""Agents, run by the framework of their plugin."""

from abc import abstractmethod
from typing import Any, ClassVar, Self

from pydantic import Field, model_validator

from agent.messages import Message
from agent.model import PRICE_PARAMS, UNSUPPORTED_PARAMS, Model
from agent.plugin import Plugin
from agent.strict import StrictModel
from agent.usage import Usage


class AgentResult(StrictModel):
    """What an Agent produced for a Turn.

    Attributes:
        response_messages: The Messages produced in response.
        usage: Tokens consumed.
    """

    response_messages: list[Message]
    usage: Usage


class Agent(Plugin):
    """A bundle of instructions and a Model choice, run by the framework of its plugin.

    Attributes:
        instructions: What the Agent is told to do.
        model_name: Name of the Model the Agent normally uses.
        model_params: Extra arguments for the Model's calls; they win over the Model's own.
    """

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "agent.agents"

    instructions: str
    model_name: str
    model_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _model_params_do_not_set_prices(self) -> Self:
        for param in PRICE_PARAMS:
            if param in self.model_params:
                msg = f"Invalid 'model_params': sets {param!r}; prices belong to the Model"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _model_params_are_supported(self) -> Self:
        for param in UNSUPPORTED_PARAMS:
            if param in self.model_params:
                msg = f"Invalid 'model_params': {param!r} is not supported"
                raise ValueError(msg)
        return self

    async def run(self, model: Model, history: list[Message]) -> AgentResult:
        """Run the Agent once.

        Args:
            model: The Model for the Turn.
            history: All Messages so far, ending with the new user Message.

        Returns:
            The response Messages and the Usage.

        Raises:
            AgentFailedError: If the run fails; the error carries the tokens spent.
        """
        return await self._run(model.with_params(self.model_params), history)

    @abstractmethod
    async def _run(self, model: Model, history: list[Message]) -> AgentResult:
        """Run the Agent on its framework.

        Args:
            model: The Model with the Agent's parameters already merged in.
            history: All Messages so far, ending with the new user Message.

        Returns:
            The response Messages and the Usage.

        Raises:
            AgentFailedError: If the run fails; the error carries the tokens spent.
        """
