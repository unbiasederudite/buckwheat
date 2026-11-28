"""Plugins: configuration items that select their class by `type`."""

from collections.abc import Callable
from importlib import import_module
from typing import ClassVar, Self

from agent.exceptions import ConfigError, describe_error
from agent.loader import load_object
from agent.strict import StrictModel


class Plugin(StrictModel):
    """The base of a family whose configuration items pick their plugin by `type`."""

    # A family declares its own dict of plugins and the package that holds its built-in plugins.
    _plugins: ClassVar[dict[str, type["Plugin"]]]
    _package_name: ClassVar[str]

    @classmethod
    def register_plugin[P: Plugin](cls, type_name: str) -> Callable[[type[P]], type[P]]:
        """Register a plugin under a type name.

        Args:
            type_name: The `type` value that selects the plugin.

        Returns:
            A class decorator that registers the plugin.

        Raises:
            ValueError: If the decorator is applied to a class that is not a plugin of this
                family, or the name contains ':' or is already registered.
        """

        def decorator(plugin: type[P]) -> type[P]:
            if ":" in type_name:
                msg = f"Cannot register type {type_name!r}: the name cannot contain ':'"
                raise ValueError(msg)
            if not issubclass(plugin, cls) or plugin is cls:
                msg = f"Cannot register type {type_name!r}: not a subclass of {cls.__name__}"
                raise ValueError(msg)
            if type_name in cls._plugins:
                msg = f"Cannot register type {type_name!r}: already registered"
                raise ValueError(msg)
            cls._plugins[type_name] = plugin
            return plugin

        return decorator

    @classmethod
    def build_plugin(cls, entry: object) -> Self:
        """Build the plugin that a configuration entry names by its `type`.

        Args:
            entry: An object with a `type` and the plugin's own fields.

        Returns:
            The plugin built from the entry's other fields.

        Raises:
            ValueError: If the entry is not an object, its `type` is missing or unknown, or its
                fields are invalid.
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
            plugin = cls.get_plugin(type_name)
        except ConfigError as error:
            raise ValueError(str(error)) from error
        return plugin.model_validate(fields)

    @classmethod
    def get_plugin(cls, type_name: str) -> type[Self]:
        """Find the plugin a type name selects.

        Args:
            type_name: A registered name, a module name of the family's package, or a
                `module:Class` path.

        Returns:
            The plugin.

        Raises:
            ConfigError: If the type is unknown, the path cannot be loaded, or the result is not a
                plugin of this family.
        """
        found = (
            load_object(type_name) if ":" in type_name else cls._get_registered_plugin(type_name)
        )
        if not (isinstance(found, type) and issubclass(found, cls) and found is not cls):
            msg = f"Cannot load class {type_name!r}: not a subclass of {cls.__name__}"
            raise ConfigError(msg)
        return found

    def check_setup(self) -> None:
        """Check the plugin's settings at startup, opening nothing.

        Raises:
            ConfigError: If a setting points to something that does not work.
        """

    @classmethod
    def _get_registered_plugin(cls, type_name: str) -> type["Plugin"]:
        if type_name not in cls._plugins:
            module_name = f"{cls._package_name}.{type_name}"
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
            if type_name not in cls._plugins:
                msg = f"Unknown type {type_name!r}"
                raise ConfigError(msg)
        return cls._plugins[type_name]
