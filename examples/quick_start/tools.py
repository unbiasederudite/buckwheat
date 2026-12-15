"""The function of the quick start's Tool."""

# The model sees a function's name, type hints and the first paragraph of its docstring.

from datetime import datetime
from zoneinfo import ZoneInfo


def current_time(timezone: str = "UTC") -> str:
    """Get the current date and time in an IANA timezone, such as Europe/Vienna.

    Args:
        timezone: The name of the IANA timezone; UTC if omitted.

    Returns:
        The date and time as ISO 8601 text, to the second.
    """
    return datetime.now(ZoneInfo(timezone)).isoformat(timespec="seconds")
