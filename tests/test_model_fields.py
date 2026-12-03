"""The rules every field of the package's Pydantic models follows."""

from importlib import import_module
from pkgutil import walk_packages
from types import NoneType
from typing import get_args

import pytest
from pydantic import AllowInfNan, Strict
from pydantic.fields import FieldInfo

import buckwheat
from buckwheat.cost import Cost
from buckwheat.messages import Message, TextPart
from buckwheat.strict import StrictModel
from buckwheat.turn import Turn

MODELS = sorted(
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
    pytest.param(field, id=f"{model.__name__}.{name}")
    for model in MODELS
    for name, field in model.model_fields.items()
    if name in model.__annotations__
]


def types_of(field: FieldInfo) -> set[object]:
    return set(get_args(field.annotation)) or {field.annotation}


@pytest.mark.parametrize("field", FIELDS)
def test_a_number_or_boolean_field_accepts_no_other_type(field: FieldInfo) -> None:
    if types_of(field) & {int, float, bool}:
        assert Strict(strict=True) in field.metadata


@pytest.mark.parametrize("field", FIELDS)
def test_a_decimal_number_field_is_declared_to_reject_infinity_and_nan(field: FieldInfo) -> None:
    if float in types_of(field):
        assert AllowInfNan(allow_inf_nan=False) in field.metadata


@pytest.mark.parametrize("field", FIELDS)
def test_a_field_that_can_be_none_may_be_left_out(field: FieldInfo) -> None:
    if NoneType in types_of(field):
        assert not field.is_required()


@pytest.mark.parametrize("amount", [float("inf"), float("nan")])
def test_a_cost_is_a_finite_amount(amount: float) -> None:
    with pytest.raises(ValueError, match="usd"):
        Cost(usd=amount)


def test_a_turn_needs_only_its_model_and_user_message() -> None:
    user_message = Message(role="user", parts=[TextPart(text="Hi")])

    turn = Turn(requested_model_id="test/model", user_message=user_message)

    assert (turn.turn_id, turn.offered_tool_names, turn.response_messages) == (None, [], [])
    assert (turn.spend, turn.error_message) == ({}, None)
