"""A sample family for registry tests; its modules are only imported on demand."""

from typing import Protocol

from agent.registry import Registry


class Greeter(Protocol):
    def greet(self) -> str: ...


registry = Registry[Greeter]("greeter", package_name="registry_samples")
