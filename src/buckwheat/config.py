"""The Config and its loader."""

from pathlib import Path
from typing import Annotated, Self

from pydantic import BeforeValidator, Field, SerializeAsAny, ValidationError, model_validator

from buckwheat.agents.base import Agent
from buckwheat.compaction.base import Compaction
from buckwheat.exceptions import ConfigError, describe_error
from buckwheat.memory.base import Memory
from buckwheat.model import Model
from buckwheat.plugin import Plugin
from buckwheat.strict import StrictModel
from buckwheat.tools.base import Tool

MemoryEntry = Annotated[Memory, BeforeValidator(Memory.build_plugin), SerializeAsAny()]
ToolEntry = Annotated[Tool, BeforeValidator(Tool.build_plugin), SerializeAsAny()]
AgentEntry = Annotated[Agent, BeforeValidator(Agent.build_plugin), SerializeAsAny()]
CompactionEntry = Annotated[Compaction, BeforeValidator(Compaction.build_plugin), SerializeAsAny()]


class Config(StrictModel):
    """The validated Models, Tools, Agents, Memory, Compaction and message limit."""

    memory: MemoryEntry
    """Where Sessions are stored."""

    models: dict[str, Model]
    """The Models, each under a name you choose."""

    tools: dict[str, ToolEntry] = Field(default_factory=dict)
    """The Tools, each under a name you choose."""

    agents: dict[str, AgentEntry]
    """The Agents, each under a name you choose."""

    compaction: CompactionEntry | None = None
    """How Session histories are shortened; no compaction if not set."""

    max_user_message_chars: int | None = Field(default=None, gt=0, strict=True)
    """The most characters in a user message; no limit if not set."""

    @model_validator(mode="after")
    def _names_refer_to_known_models_and_tools(self) -> Self:
        for agent_name, agent in self.agents.items():
            if agent.model_name not in self.models:
                msg = f"Agent {agent_name!r} names unknown model {agent.model_name!r}"
                raise ValueError(msg)
            for tool_name in agent.tool_names:
                if tool_name not in self.tools:
                    msg = f"Agent {agent_name!r} names unknown tool {tool_name!r}"
                    raise ValueError(msg)
        if self.compaction is not None and self.compaction.model_name not in {None, *self.models}:
            msg = f"Compaction names unknown model {self.compaction.model_name!r}"
            raise ValueError(msg)
        return self

    def plugins(self) -> dict[str, Plugin]:
        """List the configured plugins.

        Returns:
            The plugins, by their location in the configuration.
        """
        agents = {f"agents.{agent_name}": agent for agent_name, agent in self.agents.items()}
        tools = {f"tools.{tool_name}": tool for tool_name, tool in self.tools.items()}
        compaction = {} if self.compaction is None else {"compaction": self.compaction}
        return {"memory": self.memory, **tools, **agents, **compaction}


def load_config(path: Path | str) -> Config:
    """Load and validate a configuration file.

    Args:
        path: The JSON file to read.

    Returns:
        The validated Config.

    Raises:
        ConfigError: If the file cannot be read or its contents are invalid.
    """
    path = Path(path)
    try:
        config_bytes = path.read_bytes()
    except OSError as error:
        msg = f"Cannot read config file (Caused by {describe_error(error, show_message=True)})"
        raise ConfigError(msg) from error
    try:
        return Config.model_validate_json(config_bytes)
    except ValidationError as error:
        msg = f"Invalid config file {path}:\n{error}"
        raise ConfigError(msg) from error
