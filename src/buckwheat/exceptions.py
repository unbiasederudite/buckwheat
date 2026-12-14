"""The errors the package raises."""


class AgentError(Exception):
    """The base class of the package's errors."""


class SessionNotFoundError(AgentError):
    """A Session that does not exist."""


class SessionBusyError(AgentError):
    """A Session that is already running a Turn."""


class AgentFailedError(AgentError):
    """A failed run of an Agent."""


class ModelFailedError(AgentError):
    """A model call that its limit refused, or whose response could not be used."""


class CompactorFailedError(AgentError):
    """A Compactor that failed to decide or to replace the Turns."""


class ToolFailedError(AgentError):
    """A failed Tool call."""


class TurnFailedError(AgentError):
    """A failed Turn."""
