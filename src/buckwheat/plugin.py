"""The base of all plugins."""

from collections.abc import Mapping
from typing import Any, ClassVar

from buckwheat.exceptions import ConfigError, describe_error
from buckwheat.registry import PluginRegistry
from buckwheat.strict import StrictModel


class Plugin(StrictModel):
    """The shared base of the `Agent`, `Tool`, `SessionStore` and `Compactor` plugins."""

    registry: ClassVar[PluginRegistry[Any]]

    def __init_subclass__(cls, package_name: str | None = None, **kwargs: Any) -> None:
        """Give a new family its own registry."""
        super().__init_subclass__(**kwargs)
        if package_name is not None:
            cls.registry = PluginRegistry(cls, package_name)

    def check_setup(self) -> None:
        """Check the plugin's settings, without opening anything.

        Raises:
            ConfigError: If a setting does not work.
        """


def check_plugins(plugins: Mapping[str, Plugin]) -> None:
    """Check the settings of plugins, without opening anything.

    Args:
        plugins: The plugins, by their location, such as `tools.add`.

    Raises:
        ConfigError: If a plugin fails its check.
    """
    for location, plugin in plugins.items():
        try:
            plugin.check_setup()
        except ConfigError as error:
            msg = f"Cannot set up {location} (Caused by {describe_error(error, show_message=True)})"
            raise ConfigError(msg) from error
