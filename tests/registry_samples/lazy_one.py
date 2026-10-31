from registry_samples import registry


@registry.register("lazy_one")
class LazyOne:
    def greet(self) -> str:
        return "loaded lazily"
