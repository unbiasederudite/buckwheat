import sys
from typing import Protocol

import pytest

from agent.exceptions import ConfigError
from agent.frameworks.base import Framework
from agent.registry import Registry
from fakes import EchoFramework
from registry_samples import registry as sample_registry


class Greeter(Protocol):
    def greet(self) -> str: ...


class Plain:
    def greet(self) -> str:
        return "hello"


def make_registry() -> Registry[Greeter]:
    return Registry[Greeter]("greeter", package_name="registry_samples")


def test_build_creates_the_registered_class_with_the_given_arguments() -> None:
    registry = make_registry()

    @registry.register("polite")
    class Polite:
        def __init__(self, name: str) -> None:
            self.name = name

        def greet(self) -> str:
            return f"Good day, {self.name}"

    greeter = registry.build({"type": "polite", "name": "Ann"})

    assert isinstance(greeter, Polite)
    assert greeter.greet() == "Good day, Ann"


def test_build_imports_the_module_named_after_the_type_on_demand() -> None:
    assert "registry_samples.lazy_one" not in sys.modules

    greeter = sample_registry.build({"type": "lazy_one"})

    assert greeter.greet() == "loaded lazily"
    assert "registry_samples.lazy_one" in sys.modules


def test_build_accepts_a_dotted_path_to_an_unregistered_class() -> None:
    registry = Registry[Framework]("framework", package_name="agent.frameworks")

    framework = registry.build({"type": "fakes:EchoFramework"})

    assert isinstance(framework, EchoFramework)


def test_unknown_type_raises_config_error_listing_the_known_types() -> None:
    registry = make_registry()
    registry.register("polite")(Plain)

    with pytest.raises(ConfigError, match=r"Unknown greeter type 'rude'.*polite"):
        registry.build({"type": "rude"})


def test_registering_a_type_name_twice_is_rejected() -> None:
    registry = make_registry()
    registry.register("polite")(Plain)

    with pytest.raises(ValueError, match="polite"):
        registry.register("polite")(Plain)


def test_entry_without_a_type_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="type"):
        make_registry().build({"name": "Ann"})


@pytest.mark.parametrize("path", ["no_such_module_xyz:Thing", "fakes:NoSuchClass"])
def test_bad_dotted_path_raises_config_error(path: str) -> None:
    with pytest.raises(ConfigError, match=path):
        make_registry().build({"type": path})


def test_a_missing_dependency_inside_a_builtin_is_not_reported_as_an_unknown_type() -> None:
    with pytest.raises(ModuleNotFoundError, match="a_package_that_is_not_installed"):
        sample_registry.build({"type": "needs_missing"})


def test_dotted_path_to_something_that_is_not_a_class_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="not a class"):
        make_registry().build({"type": "os:getcwd"})


def test_a_non_string_type_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="must be a string"):
        make_registry().build({"type": 123})


def test_unknown_type_containing_a_dot_is_reported_as_unknown() -> None:
    with pytest.raises(ConfigError, match=r"Unknown greeter type 'rude\.polite'"):
        make_registry().build({"type": "rude.polite"})


def test_a_constructor_failure_becomes_a_config_error_naming_the_entry() -> None:
    registry = make_registry()

    @registry.register("fragile")
    class Fragile:
        def __init__(self) -> None:
            msg = "cannot connect"
            raise RuntimeError(msg)

        def greet(self) -> str:
            return ""

    with pytest.raises(ConfigError, match=r"fragile.*cannot connect") as raised:
        registry.build({"type": "fragile"})

    assert isinstance(raised.value.__cause__, RuntimeError)


def test_unexpected_arguments_become_a_config_error_naming_the_entry() -> None:
    registry = make_registry()
    registry.register("plain")(Plain)

    with pytest.raises(ConfigError, match=r"plain.*retries"):
        registry.build({"type": "plain", "retries": 3})
