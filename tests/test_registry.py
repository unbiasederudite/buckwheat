"""Tests of a PluginRegistry on its own, without a Plugin family."""

import pytest
from pydantic import BaseModel, ValidationError

from buckwheat.exceptions import ConfigError
from buckwheat.registry import PluginRegistry


class Animal(BaseModel):
    legs: int = 4


class Bird(Animal):
    legs: int = 2


def make_registry() -> PluginRegistry[Animal]:
    return PluginRegistry(Animal, "no_such_package")


def test_a_registered_class_is_found_by_its_name_and_built_from_an_entry() -> None:
    registry = make_registry()
    registry.register("bird")(Bird)

    assert registry.get("bird") is Bird
    assert registry.build({"type": "bird"}) == Bird()
    assert registry.build({"type": "bird", "legs": 1}).legs == 1


def test_register_returns_the_class_so_that_it_works_as_a_decorator() -> None:
    registry = make_registry()

    @registry.register("bird")
    class Sparrow(Bird):
        pass

    assert registry.get("bird") is Sparrow


def test_two_registries_do_not_share_names() -> None:
    first, second = make_registry(), make_registry()
    first.register("bird")(Bird)

    with pytest.raises(ConfigError, match="Unknown type 'bird'"):
        second.get("bird")


def test_the_family_itself_and_other_classes_cannot_be_registered() -> None:
    registry = make_registry()

    with pytest.raises(ValueError, match="not a subclass of Animal"):
        registry.register("animal")(Animal)
    with pytest.raises(ValueError, match="not a subclass of Animal"):
        registry.register("model")(BaseModel)


def test_invalid_fields_of_an_entry_raise_a_validation_error() -> None:
    registry = make_registry()
    registry.register("bird")(Bird)

    with pytest.raises(ValidationError, match="legs"):
        registry.build({"type": "bird", "legs": "many"})


def test_a_name_that_is_a_built_in_module_cannot_be_taken_by_another_class() -> None:
    registry = PluginRegistry(Animal, "plugin_samples")  # it has a module `lazy_one`

    with pytest.raises(ValueError, match="Cannot register type 'lazy_one': it is a built-in type"):
        registry.register("lazy_one")(Bird)


def test_a_built_in_may_register_its_own_name() -> None:
    registry = PluginRegistry(Animal, "plugin_samples")

    class Own(Bird):
        pass

    Own.__module__ = "plugin_samples.lazy_one"

    assert registry.register("lazy_one")(Own) is Own
