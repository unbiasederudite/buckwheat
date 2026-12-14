"""Tests of the ModelCallBudget."""

import pytest

from buckwheat.exceptions import ModelFailedError
from buckwheat.model.model_call_budget import ModelCallBudget
from buckwheat.model.model_call_ledger import ModelCallLedger
from buckwheat.model.spend import Spend


def record_calls(model_call_ledger: ModelCallLedger, count: int) -> None:
    for _ in range(count):
        model_call_ledger.record("m", "reply", Spend(input_tokens=1, output_tokens=1, cost_usd=0.0))


def test_a_budget_allows_calls_until_the_maximum_is_made() -> None:
    model_call_ledger = ModelCallLedger()
    budget = ModelCallBudget(model_call_ledger, 2)

    budget.check()
    record_calls(model_call_ledger, 1)
    budget.check()
    record_calls(model_call_ledger, 1)
    with pytest.raises(
        ModelFailedError,
        match=r"^Cannot call model: 2 calls made, the limit is 2 \('max_model_calls'\)$",
    ):
        budget.check()


def test_a_budget_counts_only_the_calls_made_after_it_was_made() -> None:
    model_call_ledger = ModelCallLedger()
    record_calls(model_call_ledger, 3)
    budget = ModelCallBudget(model_call_ledger, 1)

    budget.check()
    record_calls(model_call_ledger, 1)
    with pytest.raises(ModelFailedError, match=r"^Cannot call model: 1 calls made, the limit is 1"):
        budget.check()


def test_a_budget_of_no_calls_refuses_the_first_call() -> None:
    budget = ModelCallBudget(ModelCallLedger(), 0)

    with pytest.raises(ModelFailedError, match="0 calls made, the limit is 0"):
        budget.check()
