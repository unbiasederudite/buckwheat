"""Errors raised by the package."""

from agent.usage import Usage


class ConfigError(Exception):
    """The configuration is invalid or inconsistent."""


class NotAllowedError(Exception):
    """A request named an Agent or a Model that is not available."""


class SessionNotFoundError(Exception):
    """The requested Session does not exist.

    Attributes:
        session_id: The id that was not found.
    """

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The id that was not found.
        """
        super().__init__(f"Session {session_id!r} not found")
        self.session_id = session_id


class SessionBusyError(Exception):
    """The Session is already running a Turn.

    Attributes:
        session_id: The busy Session.
    """

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The busy Session.
        """
        super().__init__(f"Session {session_id!r} is busy")
        self.session_id = session_id


class AgentFailedError(Exception):
    """An Agent run failed after spending tokens.

    Attributes:
        usage: Tokens spent before the failure.
    """

    def __init__(self, error_message: str, usage: Usage) -> None:
        """Create the error.

        Args:
            error_message: What went wrong.
            usage: Tokens spent before the failure.
        """
        super().__init__(error_message)
        self.usage = usage


class TurnFailedError(Exception):
    """A Turn failed; its Usage was kept."""


def describe_error(error: Exception) -> str:
    """Describe an error by its class name and message.

    Args:
        error: The error to describe.

    Returns:
        `ClassName: message`, or only the class name if the error has no message.
    """
    error_type_name = type(error).__name__
    return f"{error_type_name}: {error}" if str(error) else error_type_name
