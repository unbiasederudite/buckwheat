"""The ToolDefinition, what a Model is told of a tool."""

from typing import Any, Protocol

TOOL_NAME_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"  # The Tool names that model providers accept.


class ToolDefinition(Protocol):
    """What a Model is told of a tool; a `Tool` is one."""

    @property
    def name(self) -> str:
        """The name the Model calls the tool by."""

    @property
    def description(self) -> str:
        """What the tool does."""

    @property
    def input_schema(self) -> dict[str, Any]:
        """The JSON schema of the arguments."""
