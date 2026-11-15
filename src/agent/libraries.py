"""Module-level settings of third-party libraries, set from the config file."""

from collections.abc import Mapping
from importlib import import_module
from typing import Any

from agent.exceptions import ConfigError, describe_error


def apply_library_settings(library_settings: Mapping[str, Mapping[str, Any]]) -> None:
    """Set module-level settings of libraries.

    Args:
        library_settings: Setting values by setting name, by module name.

    Raises:
        ConfigError: If a library cannot be loaded, has no such setting, or gets a value of the
            wrong kind.
    """
    for module_name, module_settings in library_settings.items():
        try:
            module = import_module(module_name)
        except Exception as error:
            msg = f"Cannot load library {module_name!r}: {describe_error(error)}"
            raise ConfigError(msg) from error
        for setting_name, value in module_settings.items():
            if not hasattr(module, setting_name):
                msg = f"Library {module_name!r} has no setting {setting_name!r}"
                raise ConfigError(msg)
            if isinstance(getattr(module, setting_name), bool) and not isinstance(value, bool):
                msg = (
                    f"Library {module_name!r} setting {setting_name!r} "
                    f"must be true or false, got {type(value).__name__}"
                )
                raise ConfigError(msg)
            setattr(module, setting_name, value)
