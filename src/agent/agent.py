"""Agents: instructions plus what they may use."""

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator


class Agent(BaseModel):
    """A named bundle of instructions, allowed Models and the Framework that runs it.

    Attributes:
        instructions: What the Agent is told to do.
        framework: Name of the Framework that runs this Agent.
        models: Names of the Models a Turn may use with this Agent.
        default_model: The Model used when a Turn does not pick one.
    """

    model_config = ConfigDict(frozen=True)

    instructions: str
    framework: str
    models: list[str]
    default_model: str

    @model_validator(mode="after")
    def _default_model_is_allowed(self) -> Self:
        if self.default_model not in self.models:
            msg = f"default_model {self.default_model!r} is not in models {self.models}"
            raise ValueError(msg)
        return self
