from agent.cost import Cost
from agent.ledger import SpendLedger
from agent.spend import Spend
from agent.usage import Usage


def spend(input_tokens: int, usd: float | None) -> Spend:
    return Spend(usage=Usage(input_tokens=input_tokens, output_tokens=1), cost=Cost(usd=usd))


def test_a_new_ledger_has_spent_nothing() -> None:
    assert SpendLedger().spend == {}


def test_calls_of_one_model_add_up_and_other_models_stay_apart() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", spend(10, 1.0))
    spend_ledger.record("gpt-4o-mini", spend(5, 0.5))
    spend_ledger.record("gpt-4o", spend(20, 2.0))

    assert spend_ledger.spend == {
        "gpt-4o": spend(30, 3.0).model_copy(
            update={"usage": Usage(input_tokens=30, output_tokens=2)}
        ),
        "gpt-4o-mini": spend(5, 0.5),
    }


def test_an_unknown_cost_makes_that_models_cost_unknown() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", spend(10, 1.0))
    spend_ledger.record("gpt-4o", spend(10, None))

    assert spend_ledger.spend["gpt-4o"].cost == Cost(usd=None)
