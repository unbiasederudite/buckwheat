"""The base of all plugins."""

from collections.abc import Callable
from importlib import import_module
from typing import ClassVar, Self

from buckwheat.exceptions import ConfigError, describe_error
from buckwheat.loader import load_object
from buckwheat.strict import StrictModel


class Plugin(StrictModel):
    """The shared base of the `Agent`, `Tool`, `Memory` and `Compaction` plugins."""

    # A family declares its own dict of plugins and the package that holds its built-in plugins.
    _plugins: ClassVar[dict[str, type["Plugin"]]]
    _package_name: ClassVar[str]

    @classmethod
    def register_plugin[P: Plugin](cls, type_name: str) -> Callable[[type[P]], type[P]]:
        """Register a plugin under a type name.

        Args:
            type_name: The `type` value that selects the plugin.

        Returns:
            The class decorator.

        Raises:
            ValueError: If this class is `Plugin`, the decorated class is not its subclass, or the
                name contains ':' or is already registered.
        """

        def decorator(plugin: type[P]) -> type[P]:
            cls._check_holds_plugins()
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
        """Build a plugin from a configuration entry.

        Args:
            entry: An object with a `type` and the plugin's own fields.

        Returns:
            The plugin.

        Raises:
            ValueError: If this class is `Plugin`, or the entry is not an object, its `type` is
                missing or unknown, or its fields are invalid.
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
        """Get the plugin class for a type name.

        Args:
            type_name: A registered name, the module name of a built-in plugin, or a
                `module:Class` path.

        Returns:
            The plugin class.

        Raises:
            ConfigError: If no subclass of this class can be loaded for the name.
            ValueError: If this class is `Plugin`.
        """
        cls._check_holds_plugins()
        found = (
            load_object(type_name) if ":" in type_name else cls._get_registered_plugin(type_name)
        )
        if not (isinstance(found, type) and issubclass(found, cls) and found is not cls):
            msg = f"Cannot load class {type_name!r}: not a subclass of {cls.__name__}"
            raise ConfigError(msg)
        return found

    def check_setup(self) -> None:
        """Check the plugin's settings, without opening anything.

        Raises:
            ConfigError: If a setting does not work.
        """

    @classmethod
    def _check_holds_plugins(cls) -> None:
        if not hasattr(cls, "_plugins"):
            msg = f"Cannot use {cls.__name__}: call this on Agent, Tool, Memory or Compaction"
            raise ValueError(msg)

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
