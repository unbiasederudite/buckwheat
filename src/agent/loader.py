"""Loading Python objects from `module:name` paths."""

from collections.abc import Callable
from pkgutil import resolve_name
from typing import Any

from agent.exceptions import ConfigError, describe_error


def load_object(path: str) -> Any:
    """Import the attribute a `module:name` path points at.

    Args:
        path: The `module:name` path.

    Returns:
        The attribute.

    Raises:
        ConfigError: If the path is malformed or the module or attribute cannot be loaded.
    """
    module_name, _, attribute_name = path.partition(":")
    if not module_name or not attribute_name:
        msg = f"Cannot load {path!r}: expected 'module:name'"
        raise ConfigError(msg)
    try:
        return resolve_name(path)
    except Exception as error:
        msg = f"Cannot load {path!r} (Caused by {describe_error(error, show_message=True)})"
        raise ConfigError(msg) from error


def load_function(path: str, key: str) -> Callable[..., Any]:
    """Import the function a `module:name` path points at.

    Args:
        path: The `module:name` path.
        key: The config key that holds the path, named in the error.

    Returns:
        The function.

    Raises:
        ConfigError: If the path cannot be loaded or does not point at a callable.
    """
    function = load_object(path)
    if not callable(function):
        msg = f"Invalid {key!r}: {path!r} is not callable"
        raise ConfigError(msg)
    return function  # type: ignore[no-any-return]
