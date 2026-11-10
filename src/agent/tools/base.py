"""The contract every Tool plugin fulfils."""

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from agent.plugin import Plugin


class Tool(Plugin):
    """A capability an Agent may call; each tool is a plugin selected by `type`."""

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "agent.tools"

    @property
    @abstractmethod
    def description(self) -> str:
        """What the tool does."""

    @property
    @abstractmethod
    def input_schema(self) -> dict[str, Any]:
        """The JSON schema of the tool's arguments."""

    @abstractmethod
    async def call(self, arguments: Mapping[str, Any]) -> str:
        """Call the tool.

        Args:
            arguments: The tool's arguments, by name.

        Returns:
            The result as text.

        Raises:
            ToolFailedError: If the arguments are invalid or the call fails.
        """
