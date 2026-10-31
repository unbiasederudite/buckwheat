"""The single JSON configuration file."""

import json
from pathlib import Path
from typing import Any, Self

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agent.agent import Agent
from agent.exceptions import ConfigError


class Config(BaseModel):
    """The validated contents of the configuration file.

    Attributes:
        memory: Config entry for the Memory backend.
        frameworks: Config entries for the Frameworks, by name.
        agents: The Agents, by name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    memory: dict[str, Any] = Field(default_factory=lambda: {"type": "in_memory"})
    frameworks: dict[str, dict[str, Any]]
    agents: dict[str, Agent]

    @model_validator(mode="after")
    def _agents_use_known_frameworks(self) -> Self:
        for name, agent in self.agents.items():
            if agent.framework not in self.frameworks:
                msg = f"Agent {name!r} names unknown framework {agent.framework!r}"
                raise ValueError(msg)
        return self


def load_config(path: Path | str) -> Config:
    """Read and validate a configuration file.

    Args:
        path: The JSON file to read.

    Returns:
        The validated Config.
    """
    path = Path(path)
    load_dotenv(path.parent / ".env", override=False)
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError) as error:
        msg = f"Cannot read config file {path}: {error}"
        raise ConfigError(msg) from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        msg = f"Config file {path} is not valid JSON: {error}"
        raise ConfigError(msg) from error
    try:
        return Config.model_validate(data)
    except ValidationError as error:
        problems = "\n".join(
            f"  {'.'.join(str(part) for part in problem['loc']) or 'config'}: "
            f"{problem['msg'].removeprefix('Value error, ')}"
            for problem in error.errors()
        )
        msg = f"Invalid config {path}:\n{problems}"
        raise ConfigError(msg) from error
