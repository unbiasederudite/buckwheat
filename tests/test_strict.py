import importlib
import pkgutil

from pydantic import BaseModel

import agent
from agent.strict import StrictModel


def all_subclasses(cls: type[BaseModel]) -> list[type[BaseModel]]:
    found: list[type[BaseModel]] = []
    for subclass in cls.__subclasses__():
        found += [subclass, *all_subclasses(subclass)]
    return found


def test_every_pydantic_model_of_ours_is_strict_except_the_langchain_chat_model() -> None:
    for module in pkgutil.walk_packages(agent.__path__, "agent."):
        importlib.import_module(module.name)

    ours = [cls for cls in all_subclasses(BaseModel) if cls.__module__.startswith("agent.")]

    assert StrictModel in ours
    assert [cls.__name__ for cls in ours if not issubclass(cls, StrictModel)] == ["ModelChat"]
