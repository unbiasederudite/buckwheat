"""Agents: instructions plus what they may use."""

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator


class Agent(BaseModel):
    """A named bundle of instructions, allowed Models and the Framework that runs it.

    Attributes:
        instructions: What the Agent is told to do.
        framework_name: Name of the Framework that runs this Agent.
        allowed_model_names: Names of the Models a Turn may use with this Agent.
        default_model_name: Name of the Model used when a Turn does not pick one.
    """

    model_config = ConfigDict(frozen=True)

    instructions: str
    framework_name: str
    allowed_model_names: list[str]
    default_model_name: str

    @model_validator(mode="after")
    def _default_model_name_is_allowed(self) -> Self:
        if self.default_model_name not in self.allowed_model_names:
            msg = (
                f"default_model_name {self.default_model_name!r} "
                f"is not in allowed_model_names: {', '.join(self.allowed_model_names)}"
            )
            raise ValueError(msg)
        return self
