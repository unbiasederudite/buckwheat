"""The contract every Tool plugin fulfils."""

import asyncio
import logging
import time
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import Field

from agent.exceptions import ToolFailedError
from agent.logs import current_turn_fields, milliseconds_since
from agent.plugin import Plugin

logger = logging.getLogger(__name__)


class Tool(Plugin):
    """A capability an Agent may call; each tool is a plugin selected by `type`.

    Attributes:
        timeout: The most seconds a call may take; no limit if omitted.
        max_result_chars: The most characters of the result that are kept; no limit if omitted.
    """

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "agent.tools"

    timeout: float | None = Field(default=None, gt=0, strict=True, allow_inf_nan=False)
    max_result_chars: int | None = Field(default=None, gt=0, strict=True)

    @property
    @abstractmethod
    def description(self) -> str:
        """What the tool does."""

    @property
    @abstractmethod
    def input_schema(self) -> dict[str, Any]:
        """The JSON schema of the tool's arguments."""

    async def call(self, tool_name: str, arguments: Mapping[str, Any]) -> str:
        """Call the tool, within its timeout, and cut a result that is too long.

        Args:
            tool_name: The name the tool was offered under, for the log.
            arguments: The tool's arguments, by name.

        Returns:
            The result as text, cut to `max_result_chars` with a marker line if it is longer.

        Raises:
            ToolFailedError: If the arguments are invalid, the call fails or it takes longer than
                the timeout.
            Exception: Whatever else the tool's plugin raises passes through unchanged.
        """
        started = time.monotonic()
        timeout = asyncio.timeout(self.timeout)
        try:
            try:
                async with timeout:
                    result = await self._call(arguments)
            except TimeoutError as error:
                if not timeout.expired():
                    raise  # The tool's own timeout error, not ours.
                msg = f"Cannot run tool: timed out after {self.timeout} seconds"
                raise ToolFailedError(msg) from error
        except asyncio.CancelledError:
            logger.debug(
                "tool_call_finished",
                extra={
                    **current_turn_fields(),
                    "status": "cancelled",
                    "tool_name": tool_name,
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
                    "tool_name": tool_name,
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
                "tool_name": tool_name,
                "duration_ms": milliseconds_since(started),
            },
        )
        limit = self.max_result_chars
        return result if limit is None else cap_text(result, limit)

    @abstractmethod
    async def _call(self, arguments: Mapping[str, Any]) -> str:
        """Call the tool; `call` adds the timeout and the cap.

        Args:
            arguments: The tool's arguments, by name.

        Returns:
            The result as text.

        Raises:
            ToolFailedError: If the arguments are invalid or the call fails.
        """


def cap_text(text: str, limit: int) -> str:
    """Keep the beginning of a text and say how much of it was cut.

    Args:
        text: The text.
        limit: The most characters of the text to keep.

    Returns:
        The text if it fits, otherwise its first `limit` characters and a marker line with the
        sizes.
    """
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[truncated: showing {limit} of {len(text)} characters]"
