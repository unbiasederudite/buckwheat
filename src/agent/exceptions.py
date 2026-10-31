"""Errors raised by the package."""


class SessionNotFound(Exception):
    """The requested Session does not exist."""

    def __init__(self, session_id: str) -> None:
        """Create the error.

        Args:
            session_id: The id that was not found.
        """
        super().__init__(f"Session not found: {session_id}")
        self.session_id = session_id
