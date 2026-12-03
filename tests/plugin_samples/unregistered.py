"""A sample plugin module that registers nothing."""

from plugin_samples.base import Greeter


class Quiet(Greeter):
    def greet(self) -> str:
        return "..."
