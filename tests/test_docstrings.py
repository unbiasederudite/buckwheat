"""Tests that the public API is documented: fields, constants, methods, classes and functions."""

import ast
import inspect
import textwrap
from importlib import import_module
from pkgutil import walk_packages
from types import ModuleType

import pytest
from pydantic import BaseModel

import buckwheat


def _modules() -> list[ModuleType]:
    return [
        import_module(found.name)
        for found in walk_packages(buckwheat.__path__, f"{buckwheat.__name__}.")
    ]


def _models() -> list[type[BaseModel]]:
    """List the Pydantic classes the package defines, found by what they are, not by name."""
    return sorted(
        {
            value
            for module in _modules()
            for value in vars(module).values()
            if inspect.isclass(value)
            and issubclass(value, BaseModel)
            and value.__module__ == module.__name__
        },
        key=lambda model: f"{model.__module__}.{model.__qualname__}",
    )


def _has_docstring_below(body: list[ast.stmt], name: str) -> bool:
    for statement, following in zip(body, [*body[1:], None], strict=True):
        target = (
            statement.target
            if isinstance(statement, ast.AnnAssign)
            else next(iter(statement.targets), None)
            if isinstance(statement, ast.Assign)
            else None
        )
        if isinstance(target, ast.Name) and target.id == name:
            return isinstance(following, ast.Expr) and isinstance(following.value, ast.Constant)
    return False


def test_every_pydantic_field_is_described_in_a_docstring_below_it() -> None:
    models = _models()
    missing = []
    for model in models:
        body = ast.parse(textwrap.dedent(inspect.getsource(model))).body[0]
        assert isinstance(body, ast.ClassDef)
        for name in model.model_fields:
            if name in model.__annotations__ and not _has_docstring_below(body.body, name):
                missing.append(f"{model.__name__}.{name}")

    assert len(models) > 15  # the discovery really found them
    assert sorted(missing) == []


def test_every_constant_or_alias_in_all_is_described_in_a_docstring_below_it() -> None:
    constants = [
        name
        for name in buckwheat.__all__
        if not inspect.isclass(getattr(buckwheat, name))
        and not inspect.isfunction(getattr(buckwheat, name))
    ]
    missing = [
        name
        for name in constants
        if not any(
            _has_docstring_below(ast.parse(inspect.getsource(module)).body, name)
            for module in _modules()
        )
    ]

    assert constants  # `MessagePart` is one
    assert missing == []


def public_methods() -> list[tuple[str, str, object]]:
    """List the public methods of the public classes that the package defines, inherited too."""
    methods = {}
    for name in buckwheat.__all__:
        value = getattr(buckwheat, name)
        if not inspect.isclass(value):
            continue
        for base in reversed(value.__mro__):
            if base.__module__.startswith(f"{buckwheat.__name__}."):
                for method, member in vars(base).items():
                    function = getattr(member, "__func__", member)
                    if not method.startswith("_") and inspect.isfunction(function):
                        methods[name, method] = function
    return [(name, method, function) for (name, method), function in methods.items()]


@pytest.mark.parametrize(
    ("name", "method", "function"), public_methods(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_every_public_method_of_a_public_class_has_a_docstring_of_its_own(
    name: str, method: str, function: object
) -> None:
    assert function.__doc__, f"{name}.{method} has no docstring"


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in buckwheat.__all__
        if inspect.isclass(getattr(buckwheat, name)) or inspect.isfunction(getattr(buckwheat, name))
    ],
)
def test_every_public_class_and_function_has_a_docstring(name: str) -> None:
    assert getattr(buckwheat, name).__doc__, f"{name} has no docstring"
