"""Turns config entries into instances of registered classes."""

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any

from agent.exceptions import ConfigError


class Registry[T]:
    """Maps the `type` of a config entry to a class of one family."""

    def __init__(self, family: str, package: str) -> None:
        """Create an empty Registry.

        Args:
            family: What the classes are, used in error messages.
            package: Package whose modules are imported by type name when needed.
        """
        self._family = family
        self._package = package
        self._classes: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Register a class under a name.

        Args:
            name: The `type` value that selects the class.

        Returns:
            A class decorator.
        """

        def decorator(cls: type[T]) -> type[T]:
            if name in self._classes:
                msg = f"{self._family} type {name!r} is already registered"
                raise ValueError(msg)
            self._classes[name] = cls
            return cls

        return decorator

    def build(self, spec: Mapping[str, Any]) -> T:
        """Create an instance from a config entry.

        Args:
            spec: The entry; `type` selects the class, the rest are its settings.

        Returns:
            The new instance.
        """
        settings = dict(spec)
        if "type" not in settings:
            msg = f"{self._family} config is missing 'type': {dict(spec)}"
            raise ConfigError(msg)
        name = settings.pop("type")
        if not isinstance(name, str):
            msg = f"{self._family} 'type' must be a string, got {name!r}"
            raise ConfigError(msg)
        cls = self._find(name)
        try:
            return cls(**settings)
        except Exception as error:
            given = ", ".join(settings) or "no settings"
            msg = f"Cannot create {self._family} {name!r} ({given}): {error}"
            raise ConfigError(msg) from error

    def _find(self, name: str) -> type[T]:
        if ":" in name:
            module, _, attribute = name.partition(":")
            try:
                loaded = getattr(import_module(module), attribute)
            except (ImportError, AttributeError) as error:
                msg = f"Cannot load {self._family} class {name!r}: {error}"
                raise ConfigError(msg) from error
            if not isinstance(loaded, type):
                msg = f"{self._family} type {name!r} is not a class"
                raise ConfigError(msg)
            return loaded
        if name not in self._classes:
            module = f"{self._package}.{name}"
            try:
                import_module(module)
            except ModuleNotFoundError as error:
                if error.name is None or not (
                    module == error.name or module.startswith(f"{error.name}.")
                ):
                    raise
            if name not in self._classes:
                known = ", ".join(sorted(self._classes)) or "none"
                msg = f"Unknown {self._family} type {name!r}. Known types: {known}"
                raise ConfigError(msg)
        return self._classes[name]
