"""A sample plugin module that registers its plugin when imported."""

from plugin_samples.base import Greeter


@Greeter.registry.register("lazy_one")
class LazyOne(Greeter):
    def greet(self) -> str:
        return "loaded lazily"
