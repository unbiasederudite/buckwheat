"""Errors raised by the package."""

from agent.usage import Usage


class ConfigError(Exception):
    """The configuration is invalid or inconsistent."""


class NotAllowedError(Exception):
    """A Turn asked for something that is not available."""


class SessionNotFoundError(Exception):
    """The requested Session does not exist."""

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The id that was not found.
        """
        super().__init__(f"Session {session_id!r} not found")
        self.session_id = session_id


class SessionBusyError(Exception):
    """The Session is already running a Turn."""

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The busy Session.
        """
        super().__init__(f"Session {session_id!r} is busy")
        self.session_id = session_id


class FrameworkFailedError(Exception):
    """A Framework failed while running a Turn, after spending some tokens."""

    def __init__(self, error_message: str, usage: Usage) -> None:
        """Create the error.

        Args:
            error_message: What went wrong.
            usage: Tokens spent before the failure.
        """
        super().__init__(error_message)
        self.usage = usage


class TurnFailedError(Exception):
    """A Turn failed; its Messages were discarded but its Usage was kept."""
