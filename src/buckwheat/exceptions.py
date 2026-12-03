"""The package's errors and their descriptions."""


class AgentError(Exception):
    """The base of this package's errors."""


class ConfigError(AgentError):
    """The configuration is invalid or inconsistent."""


class NotAllowedError(AgentError):
    """A request is not allowed: an unknown Agent, Model or Tool, or a bad message."""


class SessionNotFoundError(AgentError):
    """The requested Session does not exist."""


class SessionBusyError(AgentError):
    """The Session is already running a Turn."""


class AgentFailedError(AgentError):
    """An Agent run failed."""


class ModelFailedError(AgentError):
    """A model call was refused, or its reply could not be used."""


class CompactionFailedError(AgentError):
    """A Compaction failed to decide or to replace the Turns."""


class ToolFailedError(AgentError):
    """A tool call failed."""


class TurnFailedError(AgentError):
    """A Turn failed."""


def describe_error(error: BaseException, *, show_message: bool = False) -> str:
    """Describe an error by its class name and, when it may be shown, its message.

    Args:
        error: The error to describe.
        show_message: Whether to also show the messages hidden by default: those of a
            `ConfigError` and of errors from outside this package.

    Returns:
        `ClassName: message`, or only the class name if the message is empty or not shown.
    """
    # A foreign message may hold a secret, and so may one a `ConfigError` quotes.
    error_type_name = type(error).__name__
    shown_by_default = isinstance(error, AgentError) and not isinstance(error, ConfigError)
    message = str(error) if show_message or shown_by_default else ""
    return f"{error_type_name}: {message}" if message else error_type_name
