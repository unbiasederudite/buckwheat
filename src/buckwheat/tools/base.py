"""The base of Tool plugins."""

import asyncio
import logging
import time
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, final

from pydantic import Field

from buckwheat.exceptions import ToolFailedError
from buckwheat.logs import current_turn_fields, milliseconds_since
from buckwheat.plugin import Plugin
from buckwheat.registry import PluginRegistry

logger = logging.getLogger(__name__)


class Tool(Plugin, package_name="buckwheat.tools"):
    """A capability that a model can call."""

    registry: ClassVar[PluginRegistry["Tool"]]

    name: str = Field(min_length=1)
    """The name a model calls the Tool by."""

    timeout: float | None = Field(default=None, gt=0, strict=True, allow_inf_nan=False)
    """The most seconds one call may take; no limit if not set."""

    max_result_chars: int | None = Field(default=None, gt=0, strict=True)
    """The most characters kept from a result; no limit if not set."""

    @property
    @abstractmethod
    def description(self) -> str:
        """What the Tool does."""

    @property
    @abstractmethod
    def input_schema(self) -> dict[str, Any]:
        """The JSON schema of the arguments."""

    @final
    async def call(self, arguments: Mapping[str, Any]) -> str:
        """Call the Tool, applying its limits.

        Args:
            arguments: The arguments, by name.

        Returns:
            The result as text; a result that is too long is cut and marked.

        Raises:
            ToolFailedError: If the call fails or times out.
            Exception: Other errors from the plugin pass through unchanged.
        """
        started = time.monotonic()
        timeout = asyncio.timeout(self.timeout)
        try:
            try:
                async with timeout:
                    result = await self._call(arguments)
            except TimeoutError as error:
                if not timeout.expired():
                    raise  # The Tool's own timeout error, not this timeout.
                msg = f"Cannot run tool: timed out after {self.timeout} seconds"
                raise ToolFailedError(msg) from error
        except asyncio.CancelledError:
            logger.debug(
                "tool_call_finished",
                extra={
                    **current_turn_fields(),
                    "status": "cancelled",
                    "tool_name": self.name,
                    "duration_ms": milliseconds_since(started),
                },
            )
            raise
        except Exception as error:
            logger.warning(
                "tool_call_finished",
                extra={
                    **current_turn_fields(),
                    "status": "failed",
                    "tool_name": self.name,
                    "duration_ms": milliseconds_since(started),
                },
                exc_info=error,
            )
            raise
        logger.debug(
            "tool_call_finished",
            extra={
                **current_turn_fields(),
                "status": "completed",
                "tool_name": self.name,
                "duration_ms": milliseconds_since(started),
            },
        )
        limit = self.max_result_chars
        return result if limit is None else cap_text(result, limit)

    @abstractmethod
    async def _call(self, arguments: Mapping[str, Any]) -> str:
        """Run the Tool, without limits.

        Args:
            arguments: The arguments, by name.

        Returns:
            The result as text.

        Raises:
            ToolFailedError: If the arguments are invalid or the call fails.

        @public
        """


def cap_text(text: str, limit: int) -> str:
    """Cap a text that is too long and mark the cut.

    Args:
        text: The text.
        limit: The most characters to keep.

    Returns:
        The text, or its first `limit` characters and a line with both sizes.
    """
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[truncated: showing {limit} of {len(text)} characters]"
