"""The rules every field of the package's Pydantic models follows."""

from collections.abc import Callable
from importlib import import_module
from pkgutil import walk_packages
from types import NoneType
from typing import Any, get_args, get_origin

import pytest
from pydantic import AllowInfNan, Strict
from pydantic.fields import FieldInfo

import buckwheat
from buckwheat.model import Model
from buckwheat.model.spend import Spend
from buckwheat.strict import StrictModel

MODELS: list[type[StrictModel]] = sorted(
    {
        value
        for found in walk_packages(buckwheat.__path__, f"{buckwheat.__name__}.")
        for value in vars(import_module(found.name)).values()
        if isinstance(value, type)
        and issubclass(value, StrictModel)
        and value.__module__ == found.name
    },
    key=lambda model: model.__name__,
)
# The fields each model declares itself: an inherited one is checked on its owner.
FIELDS = [
    (model, name)
    for model in MODELS
    for name in model.model_fields
    if name in model.__annotations__
]
assert FIELDS


def types_of(field: FieldInfo) -> set[object]:
    return set(get_args(field.annotation)) or {field.annotation}


def fields_where(condition: Callable[[FieldInfo], bool]) -> list[Any]:
    found = [
        pytest.param(model, name, id=f"{model.__name__}.{name}")
        for model, name in FIELDS
        if condition(model.model_fields[name])
    ]
    assert found  # the rule must have fields to check
    return found


@pytest.mark.parametrize(
    ("model", "name"), fields_where(lambda field: bool(types_of(field) & {int, float, bool}))
)
def test_a_number_or_boolean_field_accepts_no_other_type(
    model: type[StrictModel], name: str
) -> None:
    assert Strict(strict=True) in model.model_fields[name].metadata


@pytest.mark.parametrize(("model", "name"), fields_where(lambda field: float in types_of(field)))
def test_a_decimal_number_field_is_declared_to_reject_infinity_and_nan(
    model: type[StrictModel], name: str
) -> None:
    assert AllowInfNan(allow_inf_nan=False) in model.model_fields[name].metadata


@pytest.mark.parametrize(("model", "name"), fields_where(lambda field: NoneType in types_of(field)))
def test_a_field_that_can_be_none_may_be_left_out_and_then_is_none(
    model: type[StrictModel], name: str
) -> None:
    field = model.model_fields[name]
    assert not field.is_required()
    assert field.default == (0.0 if (model, name) == (Spend, "cost_usd") else None)


@pytest.mark.parametrize(
    ("model", "name"),
    fields_where(
        lambda field: get_origin(field.annotation) in (list, dict) and not field.is_required()
    ),
)
def test_a_list_or_dict_field_that_may_be_left_out_is_empty_then(
    model: type[StrictModel], name: str
) -> None:
    assert model.model_fields[name].get_default(call_default_factory=True) in ([], {})


def test_the_params_of_a_model_are_not_part_of_its_repr() -> None:
    model = Model(litellm_id="openai/x", litellm_params={"api_key": "sk-REPR-SECRET"})

    assert "sk-REPR-SECRET" not in repr(model)
    assert "openai/x" in repr(model)
