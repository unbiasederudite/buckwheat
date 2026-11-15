"""The single JSON configuration file."""

from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import BeforeValidator, Field, SerializeAsAny, ValidationError, model_validator

from agent.agents.base import Agent
from agent.compaction.base import Compaction
from agent.exceptions import ConfigError
from agent.memory.base import Memory
from agent.model import Model
from agent.plugin import Plugin
from agent.strict import StrictModel
from agent.tools.base import Tool

MemoryEntry = Annotated[Memory, BeforeValidator(Memory.build_plugin), SerializeAsAny()]
ToolEntry = Annotated[Tool, BeforeValidator(Tool.build_plugin), SerializeAsAny()]
AgentEntry = Annotated[Agent, BeforeValidator(Agent.build_plugin), SerializeAsAny()]
CompactionEntry = Annotated[Compaction, BeforeValidator(Compaction.build_plugin), SerializeAsAny()]


class Config(StrictModel):
    """The validated contents of the configuration file.

    Attributes:
        memory: The Memory backend.
        models: The Models, by name.
        tools: The Tools, by name.
        agents: The Agents, by name.
        compaction: How Sessions shrink their history; none if omitted.
        max_user_message_chars: The most characters of a user message; no limit if omitted.
        library_settings: Module-level settings of third-party libraries, by module name.
    """

    memory: MemoryEntry
    models: dict[str, Model]
    tools: dict[str, ToolEntry] = Field(default_factory=dict)
    agents: dict[str, AgentEntry]
    compaction: CompactionEntry | None = None
    max_user_message_chars: int | None = Field(default=None, gt=0, strict=True)
    library_settings: dict[str, dict[str, Any]] = Field(default_factory=dict)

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
        """List the plugins of the configuration.

        Returns:
            The Memory, the Tools, the Agents and the Compaction, by config location.
        """
        agents = {f"agents.{agent_name}": agent for agent_name, agent in self.agents.items()}
        tools = {f"tools.{tool_name}": tool for tool_name, tool in self.tools.items()}
        compaction = {} if self.compaction is None else {"compaction": self.compaction}
        return {"memory": self.memory, **tools, **agents, **compaction}


def load_config(path: Path | str) -> Config:
    """Read and validate a configuration file.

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
        msg = f"Cannot read config file: {error}"
        raise ConfigError(msg) from error
    try:
        return Config.model_validate_json(config_bytes)
    except ValidationError as error:
        msg = f"Invalid config file {path}:\n{error}"
        raise ConfigError(msg) from error
