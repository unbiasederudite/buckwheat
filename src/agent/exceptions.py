"""Errors raised by the package."""


class ConfigError(Exception):
    """The configuration is invalid or inconsistent."""


class NotAllowedError(Exception):
    """A request is not allowed: an unknown Agent, Model or Tool, or a bad message."""


class SessionNotFoundError(Exception):
    """The requested Session does not exist."""

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The id that was not found.
        """
        super().__init__(f"Session {session_id!r} not found")


class SessionBusyError(Exception):
    """The Session is already running a Turn."""

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The busy Session.
        """
        super().__init__(f"Session {session_id!r} is busy")


class AgentFailedError(Exception):
    """An Agent run failed."""


class ModelFailedError(Exception):
    """A model call was refused, or its reply could not be used."""


class CompactionFailedError(Exception):
    """A Compaction failed to decide or to replace the Turns."""


class ToolFailedError(Exception):
    """A tool call failed."""


class TurnFailedError(Exception):
    """A Turn failed."""


def describe_error(error: Exception) -> str:
    """Describe an error by its class name and message.

    Args:
        error: The error to describe.

    Returns:
        `ClassName: message`, or only the class name if the error has no message.
    """
    error_type_name = type(error).__name__
    return f"{error_type_name}: {error}" if str(error) else error_type_name
