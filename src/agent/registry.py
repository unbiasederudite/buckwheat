"""Turns config entries into instances of registered classes."""

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any

from agent.exceptions import ConfigError


class Registry[T]:
    """Maps the `type` of a config entry to a class of one family."""

    def __init__(self, family_name: str, package_name: str) -> None:
        """Create an empty Registry.

        Args:
            family_name: What the classes are, used in error messages.
            package_name: Package whose modules are imported by type name when needed.
        """
        self._family_name = family_name
        self._package_name = package_name
        self._classes: dict[str, type[T]] = {}

    def register(self, type_name: str) -> Callable[[type[T]], type[T]]:
        """Register a class under a type name.

        Args:
            type_name: The `type` value that selects the class.

        Returns:
            A class decorator.
        """

        def decorator(cls: type[T]) -> type[T]:
            if type_name in self._classes:
                msg = f"Cannot register {self._family_name} type {type_name!r}: already registered"
                raise ValueError(msg)
            self._classes[type_name] = cls
            return cls

        return decorator

    def build(self, entry: Mapping[str, Any]) -> T:
        """Create an instance from a config entry.

        Args:
            entry: The config entry; `type` selects the class, the rest are its arguments.

        Returns:
            The new instance.
        """
        arguments = dict(entry)
        if "type" not in arguments:
            msg = f"Missing 'type' in {self._family_name} entry: {dict(entry)}"
            raise ConfigError(msg)
        type_name = arguments.pop("type")
        if not isinstance(type_name, str):
            msg = (
                f"Invalid 'type' in {self._family_name} entry: must be a string, got {type_name!r}"
            )
            raise ConfigError(msg)
        cls = self._find(type_name)
        try:
            return cls(**arguments)
        except Exception as error:
            argument_names = ", ".join(arguments) or "no arguments"
            msg = f"Cannot create {self._family_name} {type_name!r} ({argument_names}): {error}"
            raise ConfigError(msg) from error

    def _find(self, type_name: str) -> type[T]:
        if ":" in type_name:
            module_name, _, attribute_name = type_name.partition(":")
            try:
                loaded = getattr(import_module(module_name), attribute_name)
            except (ImportError, AttributeError) as error:
                msg = f"Cannot load {self._family_name} class {type_name!r}: {error}"
                raise ConfigError(msg) from error
            if not isinstance(loaded, type):
                msg = f"Cannot load {self._family_name} class {type_name!r}: not a class"
                raise ConfigError(msg)
            return loaded
        if type_name not in self._classes:
            module_name = f"{self._package_name}.{type_name}"
            try:
                import_module(module_name)
            except ModuleNotFoundError as error:
                if error.name is None or not (
                    module_name == error.name or module_name.startswith(f"{error.name}.")
                ):
                    raise
            if type_name not in self._classes:
                known_type_names = ", ".join(sorted(self._classes)) or "none"
                msg = (
                    f"Unknown {self._family_name} type {type_name!r}. "
                    f"Known types: {known_type_names}"
                )
                raise ConfigError(msg)
        return self._classes[type_name]
