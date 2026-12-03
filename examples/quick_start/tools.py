"""Example Tools: plain Python functions, configured with `"type": "python"`."""

from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from pydantic import Field


def current_time(
    timezone: Annotated[
        str, Field(description="IANA timezone name, such as Europe/Vienna or America/New_York")
    ] = "UTC",
) -> str:
    """Get the current date and time in a timezone."""
    return datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")
