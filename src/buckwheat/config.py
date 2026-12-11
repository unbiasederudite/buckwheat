"""The Config and its loader."""

from pathlib import Path
from typing import Annotated

from pydantic import (
    BeforeValidator,
    Field,
    SerializeAsAny,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from buckwheat.agents.base import Agent
from buckwheat.exceptions import ConfigError, describe_error
from buckwheat.model import Model
from buckwheat.session_stores.base import SessionStore
from buckwheat.strict import StrictModel
from buckwheat.tools.base import Tool

SessionStoreEntry = Annotated[
    SessionStore, BeforeValidator(SessionStore.registry.build), SerializeAsAny()
]
ToolEntry = Annotated[Tool, BeforeValidator(Tool.registry.build), SerializeAsAny()]
AgentEntry = Annotated[Agent, BeforeValidator(Agent.registry.build), SerializeAsAny()]


class Config(StrictModel):
    """The validated Models, Tools, Agents and SessionStore."""

    session_store: SessionStoreEntry
    """Where Sessions are stored."""

    models: dict[str, Model]
    """The Models, each under a name you choose."""

    tools: dict[str, ToolEntry] = Field(default_factory=dict)
    """The Tools, each under a name you choose."""

    agents: dict[str, AgentEntry]
    """The Agents, each under a name you choose."""

    @field_validator("tools", mode="before")
    @classmethod
    def _name_the_tools(cls, entries: object) -> object:
        if not isinstance(entries, dict):
            return entries  # Not ours to report: the field's own validation does.
        return {name: _with_name(entry, name) for name, entry in entries.items()}

    @field_validator("agents", mode="before")
    @classmethod
    def _give_the_agents_their_objects(cls, entries: object, info: ValidationInfo) -> object:
        models, tools = info.data.get("models"), info.data.get("tools")
        if models is None or tools is None:
            return {}  # The error is in the Models or the Tools, and is reported there.
        if not isinstance(entries, dict):
            return entries  # Not ours to report: the field's own validation does.
        return {
            name: _give_objects(_with_name(entry, name), f"Agent {name!r}", models, tools)
            for name, entry in entries.items()
        }


def _with_name(entry: object, name: str) -> object:
    # The key of an entry is its name.
    if not isinstance(entry, dict):
        return entry
    if "name" in entry:
        msg = "Invalid 'name': it is the key of the entry"
        raise ValueError(msg)
    return {**entry, "name": name}


def _give_objects(
    entry: object, owner: str, models: dict[str, Model], tools: dict[str, Tool]
) -> object:
    # The entry names its Model and Tools; the plugin gets the objects.
    if not isinstance(entry, dict):
        return entry
    given = dict(entry)
    model_name = given.get("model")
    if isinstance(model_name, str):
        if model_name not in models:
            msg = f"{owner} names unknown model {model_name!r}"
            raise ValueError(msg)
        given["model"] = models[model_name]
    tool_names = given.get("tools")
    if isinstance(tool_names, list):
        for tool_name in tool_names:
            if isinstance(tool_name, str) and tool_name not in tools:
                msg = f"{owner} names unknown tool {tool_name!r}"
                raise ValueError(msg)
        given["tools"] = [tools[n] if isinstance(n, str) else n for n in tool_names]
    if "compactor" in given:
        given["compactor"] = _give_objects(given["compactor"], f"{owner} compactor", models, {})
    return given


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
