"""The family class of a sample family for Plugin tests."""

from abc import abstractmethod

from buckwheat.plugin import Plugin


class Greeter(Plugin, package_name="plugin_samples"):
    @abstractmethod
    def greet(self) -> str: ...
