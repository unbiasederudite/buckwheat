"""The base of Tool plugins."""

import asyncio
import logging
import time
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, final

from pydantic import Field

from buckwheat.exceptions import ToolFailedError
from buckwheat.logs import get_log_fields, milliseconds_since
from buckwheat.model.tool_definition import TOOL_NAME_PATTERN
from buckwheat.plugin import Plugin
from buckwheat.tracing import bind_tool_call_id, get_tool_call_id, start_as_current_span

logger = logging.getLogger(__name__)


class Tool(Plugin):
    """A capability that a model can call."""

    name: str = Field(min_length=1, pattern=TOOL_NAME_PATTERN)
    """The name a model calls the Tool by: at most 64 letters, digits, `_` and `-`."""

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
            Exception: Other errors of the Tool pass through unchanged.
        """
        attributes = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": self.name,
            "gen_ai.tool.type": "function",
        }
        if (tool_call_id := get_tool_call_id()) is not None:
            attributes["gen_ai.tool.call.id"] = tool_call_id
        if (agent_name := get_log_fields().get("agent_name")) is not None:
            attributes["gen_ai.agent.name"] = agent_name
        # The id is this call's: a Tool that calls another one doesn't pass it on.
        with (
            start_as_current_span(f"execute_tool {self.name}", attributes),
            bind_tool_call_id(None),
        ):
            started = time.monotonic()
            timeout = asyncio.timeout(self.timeout)
            try:
                try:
                    async with timeout:
                        result = await self._call(arguments)
                except TimeoutError as error:
                    if not timeout.expired():
                        raise  # The Tool's own timeout error, not this timeout.
                    msg = f"Cannot run tool: timed out after {self.timeout} seconds ('timeout')"
                    raise ToolFailedError(msg) from error
            except asyncio.CancelledError:
                logger.debug(
                    "tool_call_finished",
                    extra={
                        **get_log_fields(),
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
                        **get_log_fields(),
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
                    **get_log_fields(),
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
