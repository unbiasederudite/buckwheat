"""Tests of the ModelCallLedger."""

import pytest
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from pydantic import ValidationError

from buckwheat.model import CompletionRequest, CompletionRunner, Model
from buckwheat.model.model_call import ModelCall
from buckwheat.model.model_call_ledger import ModelCallLedger
from buckwheat.model.spend import Spend
from fakes import fake_litellm, litellm_response, tokens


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


async def test_the_context_of_an_anthropic_reply_counts_its_cached_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiteLLM turns Anthropic's separate cache counts into one prompt_tokens that holds them."""
    raw = {
        "input_tokens": 10,
        "cache_creation_input_tokens": 100,
        "cache_read_input_tokens": 2000,
        "output_tokens": 5,
    }
    usage = AnthropicConfig().calculate_usage(usage_object=raw, reasoning_content=None)
    fake_litellm(monkeypatch, litellm_response("ok", usage=usage))
    completion_runner = CompletionRunner()

    await completion_runner.arun(
        CompletionRequest(Model(litellm_id="anthropic/claude-test"), "Be brief.", [])
    )

    [call] = completion_runner.model_calls
    assert tokens(call.spend) == (2110, 5)


def test_a_model_call_without_the_id_of_its_reply_is_rejected() -> None:
    with pytest.raises(ValidationError, match="message_id"):
        ModelCall(model_id="gpt-4o", spend=spend(1, 0.0))  # type: ignore[call-arg]


def test_adding_spends_adds_their_reasoning_tokens() -> None:
    thought = Spend(output_tokens=1, reasoning_tokens=900)

    assert (thought + thought).reasoning_tokens == 1800
