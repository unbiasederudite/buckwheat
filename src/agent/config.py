"""The single JSON configuration file."""

import json
from pathlib import Path
from typing import Any, Self

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agent.agent import Agent
from agent.exceptions import ConfigError
from agent.model import Model


class Config(BaseModel):
    """The validated contents of the configuration file.

    Attributes:
        memory: Config entry for the Memory backend.
        models: The Models, by name.
        frameworks: Config entries for the Frameworks, by name.
        agents: The Agents, by name.
        library_settings: Module-level settings of third-party libraries, by module name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    memory: dict[str, Any] = Field(default_factory=lambda: {"type": "in_memory"})
    models: dict[str, Model]
    frameworks: dict[str, dict[str, Any]]
    agents: dict[str, Agent]
    library_settings: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _agents_use_known_frameworks_and_models(self) -> Self:
        for agent_name, agent in self.agents.items():
            if agent.framework_name not in self.frameworks:
                msg = f"Agent {agent_name!r} names unknown framework {agent.framework_name!r}"
                raise ValueError(msg)
            for model_name in agent.allowed_model_names:
                if model_name not in self.models:
                    msg = f"Agent {agent_name!r} names unknown model {model_name!r}"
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
        config_text = path.read_text()
    except (OSError, UnicodeDecodeError) as error:
        msg = f"Cannot read config file {path}: {error}"
        raise ConfigError(msg) from error
    try:
        config_data = json.loads(config_text)
    except json.JSONDecodeError as error:
        msg = f"Invalid JSON in config file {path}: {error}"
        raise ConfigError(msg) from error
    try:
        return Config.model_validate(config_data)
    except ValidationError as error:
        problem_lines = "\n".join(
            f"  {'.'.join(str(part) for part in problem['loc']) or 'config'}: "
            f"{problem['msg'].removeprefix('Value error, ')}"
            for problem in error.errors()
        )
        msg = f"Invalid config file {path}:\n{problem_lines}"
        raise ConfigError(msg) from error
