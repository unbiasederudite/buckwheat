"""Tests that the package's Pydantic models are strict."""

import importlib
import pkgutil
import sys

from pydantic import BaseModel

import buckwheat
from buckwheat.strict import StrictModel


def defined_by_the_package(cls: type[BaseModel]) -> bool:
    # Libraries make classes at run time and may label them with a module of ours.
    module = sys.modules.get(cls.__module__)
    return cls.__module__.startswith("buckwheat.") and getattr(module, cls.__name__, None) is cls


def all_subclasses(cls: type[BaseModel]) -> list[type[BaseModel]]:
    found: list[type[BaseModel]] = []
    for subclass in cls.__subclasses__():
        found += [subclass, *all_subclasses(subclass)]
    return found


def test_every_pydantic_model_of_ours_is_strict() -> None:
    for module in pkgutil.walk_packages(buckwheat.__path__, "buckwheat."):
        importlib.import_module(module.name)

    ours = [cls for cls in all_subclasses(BaseModel) if defined_by_the_package(cls)]

    assert StrictModel in ours
    assert [cls.__name__ for cls in ours if not issubclass(cls, StrictModel)] == []


def test_every_pydantic_model_of_ours_rejects_unknown_fields_and_is_frozen_but_two() -> None:
    for module in pkgutil.walk_packages(buckwheat.__path__, "buckwheat."):
        importlib.import_module(module.name)

    ours = [cls for cls in all_subclasses(StrictModel) if defined_by_the_package(cls)]

    assert ours
    assert [cls.__name__ for cls in ours if cls.model_config.get("extra") != "forbid"] == []
    not_frozen = [cls.__name__ for cls in ours if not cls.model_config.get("frozen")]
    assert sorted(not_frozen) == [
        "LangChainModel",
        "LangChainTool",
    ]  # LangChain sets fields of its own
