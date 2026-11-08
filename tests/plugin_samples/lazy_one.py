from plugin_samples.base import Greeter


@Greeter.register_plugin("lazy_one")
class LazyOne(Greeter):
    def greet(self) -> str:
        return "loaded lazily"
