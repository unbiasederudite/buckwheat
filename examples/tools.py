"""Example Tools: plain Python functions, configured with `"type": "python"`."""

from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo


def current_time(
    timezone: Annotated[str, "IANA timezone name, such as Europe/Kyiv or America/New_York"] = "UTC",
) -> str:
    """Get the current date and time in a timezone."""
    return datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")
