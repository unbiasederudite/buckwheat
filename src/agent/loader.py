"""Loading Python objects from `module:name` paths."""

from pkgutil import resolve_name
from typing import Any

from agent.exceptions import ConfigError


def load_object(path: str) -> Any:
    """Import the attribute a `module:name` path points at.

    Args:
        path: The `module:name` path.

    Returns:
        The attribute.

    Raises:
        ConfigError: If the path is malformed or the module or attribute cannot be found.
    """
    module_name, _, attribute_name = path.partition(":")
    if not module_name or not attribute_name:
        msg = f"Cannot load {path!r}: expected 'module:name'"
        raise ConfigError(msg)
    try:
        return resolve_name(path)
    except (ImportError, AttributeError, ValueError) as error:
        msg = f"Cannot load {path!r}: {error}"
        raise ConfigError(msg) from error
