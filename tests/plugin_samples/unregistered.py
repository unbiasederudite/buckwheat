from plugin_samples.base import Greeter


class Quiet(Greeter):
    def greet(self) -> str:
        return "..."
