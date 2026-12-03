"""The family class of a sample family for Plugin tests."""

from abc import abstractmethod
from typing import ClassVar

from buckwheat.plugin import Plugin


class Greeter(Plugin):
    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "plugin_samples"

    @abstractmethod
    def greet(self) -> str: ...
