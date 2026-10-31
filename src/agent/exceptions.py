"""Errors raised by the package."""

from agent.usage import Usage


class ConfigError(Exception):
    """The configuration is invalid or inconsistent."""


class NotAllowed(Exception):
    """A Turn asked for something that is not available."""


class SessionNotFound(Exception):
    """The requested Session does not exist."""

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The id that was not found.
        """
        super().__init__(f"Session not found: {session_id}")
        self.session_id = session_id


class SessionBusy(Exception):
    """The Session is already running a Turn."""

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The busy Session.
        """
        super().__init__(f"Session is busy: {session_id}")
        self.session_id = session_id


class FrameworkFailed(Exception):
    """A Framework failed while running a Turn, after spending some tokens."""

    def __init__(self, message: str, usage: Usage) -> None:
        """Create the error.

        Args:
            message: What went wrong.
            usage: Tokens spent before the failure.
        """
        super().__init__(message)
        self.usage = usage


class TurnFailed(Exception):
    """A Turn failed; its Messages were discarded but its Usage was kept."""
