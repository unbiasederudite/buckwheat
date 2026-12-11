"""The registry of the plugin classes of one family."""

from collections.abc import Callable
from importlib import import_module
from importlib.util import find_spec
from typing import Any

from pydantic import BaseModel

from buckwheat.exceptions import ConfigError, describe_error
from buckwheat.loader import load_object


class PluginRegistry[P: BaseModel]:
    """The plugin classes of one family: it finds them by `type` and builds them from entries."""

    def __init__(self, family: type[P], package_name: str) -> None:
        """Create an empty registry.

        Args:
            family: The base class of the plugins.
            package_name: The package whose modules hold the family's built-in plugins.
        """
        self._family = family
        self._package_name = package_name
        self._plugins: dict[str, type[Any]] = {}

    def register[Q: BaseModel](self, type_name: str) -> Callable[[type[Q]], type[Q]]:
        """Register a plugin under a type name.

        Args:
            type_name: The `type` value that selects the plugin.

        Returns:
            The class decorator.

        Raises:
            ValueError: If the decorated class is not a subclass of the family, or the name
                contains ':' or is already registered.
        """

        def decorator(plugin: type[Q]) -> type[Q]:
            if ":" in type_name:
                msg = f"Cannot register type {type_name!r}: the name cannot contain ':'"
                raise ValueError(msg)
            if not self._is_plugin(plugin):
                msg = (
                    f"Cannot register type {type_name!r}: not a subclass of {self._family.__name__}"
                )
                raise ValueError(msg)
            if type_name in self._plugins:
                msg = f"Cannot register type {type_name!r}: already registered"
                raise ValueError(msg)
            if self._is_built_in_module(type_name) and plugin.__module__ != self._module_name(
                type_name
            ):
                msg = f"Cannot register type {type_name!r}: it is a built-in type"
                raise ValueError(msg)
            self._plugins[type_name] = plugin
            return plugin

        return decorator

    def get(self, type_name: str) -> type[P]:
        """Get the plugin class for a type name.

        Args:
            type_name: A registered name, the module name of a built-in plugin, or a
                `module:Class` path.

        Returns:
            The plugin class.

        Raises:
            ConfigError: If no plugin of the family can be loaded for the name.
        """
        found = load_object(type_name) if ":" in type_name else self._get_registered(type_name)
        if not self._is_plugin(found):
            msg = f"Cannot load class {type_name!r}: not a subclass of {self._family.__name__}"
            raise ConfigError(msg)
        return found

    def build(self, entry: object) -> P:
        """Build a plugin from a configuration entry.

        Args:
            entry: An object with a `type` and the plugin's own fields.

        Returns:
            The plugin.

        Raises:
            ValueError: If the entry is not an object, or its `type` is missing or unknown.
            ValidationError: If the plugin's fields are invalid.
        """
        if not isinstance(entry, dict):
            msg = "Invalid entry: must be an object"
            raise ValueError(msg)
        fields = dict(entry)
        if "type" not in fields:
            msg = "Missing 'type'"
            raise ValueError(msg)
        type_name = fields.pop("type")
        if not isinstance(type_name, str):
            msg = "Invalid 'type': must be a string"
            raise ValueError(msg)
        try:
            plugin = self.get(type_name)
        except ConfigError as error:
            raise ValueError(str(error)) from error
        return plugin.model_validate(fields)

    def _module_name(self, type_name: str) -> str:
        return f"{self._package_name}.{type_name}"

    def _is_built_in_module(self, type_name: str) -> bool:
        try:
            return find_spec(self._module_name(type_name)) is not None
        except ImportError:  # The package itself is absent: nothing is built in.
            return False

    def _is_plugin(self, found: object) -> bool:
        return (
            isinstance(found, type)
            and issubclass(found, self._family)
            and found is not self._family
        )

    def _get_registered(self, type_name: str) -> type[P]:
        if type_name not in self._plugins:
            module_name = self._module_name(type_name)
            try:
                import_module(module_name)
            except Exception as error:
                # If the plugin's module, or a package above it, is absent, the type is unknown.
                missing = error.name if isinstance(error, ModuleNotFoundError) else None
                if not f"{module_name}.".startswith(f"{missing}."):
                    msg = (
                        f"Cannot load type {type_name!r} "
                        f"(Caused by {describe_error(error, show_message=True)})"
                    )
                    raise ConfigError(msg) from error
            if type_name not in self._plugins:
                msg = f"Unknown type {type_name!r}"
                raise ConfigError(msg)
        return self._plugins[type_name]
