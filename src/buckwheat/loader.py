"""Loaders for `module:name` paths."""

from collections.abc import Callable
from pkgutil import resolve_name
from typing import Any

from buckwheat.exceptions import ConfigError, describe_error


def load_object(path: str) -> Any:
    """Load the object a `module:name` path points at.

    Args:
        path: The `module:name` path.

    Returns:
        The object.

    Raises:
        ConfigError: If the path is malformed or the object cannot be loaded.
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
    """Load the function a `module:name` path points at.

    Args:
        path: The `module:name` path.
        key: The configuration key of the path, named in errors.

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


def resolve_function(function: str | Callable[..., Any], key: str) -> Callable[..., Any]:
    """Resolve a function that is given directly or as `module:name` text.

    Args:
        function: The function, or its `module:name` path.
        key: The configuration key of the function, named in errors.

    Returns:
        The function.

    Raises:
        ConfigError: If a path cannot be loaded or does not point at a callable.
    """
    return load_function(function, key) if isinstance(function, str) else function


def name_function(function: str | Callable[..., Any]) -> str:
    """Name a function in an error: its `module:name` path.

    Args:
        function: The function, or its `module:name` path.

    Returns:
        The path.
    """
    if isinstance(function, str):
        return function
    return f"{function.__module__}:{getattr(function, '__qualname__', repr(function))}"
