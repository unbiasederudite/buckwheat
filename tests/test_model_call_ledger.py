"""Tests of the ModelCallLedger and the ModelCalls it keeps."""

from buckwheat.model.model_call import ModelCall
from buckwheat.model.model_call_ledger import ModelCallLedger
from buckwheat.model.spend import Spend


def spend(input_tokens: int, usd: float | None) -> Spend:
    return Spend(input_tokens=input_tokens, output_tokens=1, cost_usd=usd)


def test_the_calls_are_kept_one_by_one_in_the_order_they_were_made() -> None:
    model_call_ledger = ModelCallLedger()

    model_call_ledger.record("gpt-4o", "reply", spend(10, 1.0))
    model_call_ledger.record("gpt-4o-mini", "reply", spend(50, 0.5))

    assert model_call_ledger.calls == [
        ModelCall(model_id="gpt-4o", spend=spend(10, 1.0), message_id="reply"),
        ModelCall(model_id="gpt-4o-mini", spend=spend(50, 0.5), message_id="reply"),
    ]


def test_the_length_of_a_ledger_is_the_number_of_calls_recorded() -> None:
    model_call_ledger = ModelCallLedger()
    assert len(model_call_ledger) == 0

    model_call_ledger.record("gpt-4o", "reply", spend(10, 1.0))

    assert len(model_call_ledger) == 1


def test_recording_a_call_returns_the_call_that_was_recorded() -> None:
    model_call_ledger = ModelCallLedger()

    call = model_call_ledger.record("gpt-4o", "reply", spend(10, 1.0))

    assert call == ModelCall(model_id="gpt-4o", spend=spend(10, 1.0), message_id="reply")
    assert model_call_ledger.calls == [call]


def test_changing_the_returned_calls_leaves_the_ledger_alone() -> None:
    model_call_ledger = ModelCallLedger()
    model_call_ledger.record("gpt-4o", "reply", spend(10, 1.0))

    model_call_ledger.calls.clear()

    assert len(model_call_ledger.calls) == 1
