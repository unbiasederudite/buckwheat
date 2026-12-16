"""Reading a LiteLLM response."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from buckwheat.exceptions import ModelFailedError
from buckwheat.message import TextPart, ToolCallPart
from buckwheat.model.litellm_response import (
    read_finish_reason,
    read_message_parts,
    read_responded_litellm_id,
    read_spend,
)
from buckwheat.model.spend import Spend
from fakes import litellm_response, litellm_tool_call

UNREADABLE = r"^Cannot read response$"


def with_reasoning_tokens(reasoning_tokens: object, completion_tokens: int = 50) -> SimpleNamespace:
    response = litellm_response(prompt_tokens=10, completion_tokens=completion_tokens)
    response.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=reasoning_tokens)
    return response


def tool_call(arguments: object, tool_call_id: str = "call_1") -> SimpleNamespace:
    return litellm_tool_call(tool_call_id, "add", arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize("model", [None, ""], ids=["none", "empty"])
def test_a_response_that_names_no_model_has_no_responded_litellm_id(model: str | None) -> None:
    assert read_responded_litellm_id(SimpleNamespace(model=model)) is None


def test_a_response_that_cannot_be_read_has_no_responded_litellm_id_but_an_error() -> None:
    with pytest.raises(ModelFailedError, match=UNREADABLE) as raised:
        read_responded_litellm_id(SimpleNamespace())

    assert isinstance(raised.value.__cause__, AttributeError)


def test_the_responded_litellm_id_is_read_as_litellm_names_it() -> None:
    assert read_responded_litellm_id(SimpleNamespace(model="openai/gpt-4o")) == "openai/gpt-4o"


def test_the_reasoning_tokens_are_taken_out_of_the_completion_tokens() -> None:
    assert read_spend(with_reasoning_tokens(20)) == Spend(
        input_tokens=10, output_tokens=30, reasoning_tokens=20, cost_usd=None
    )


def test_reasoning_tokens_that_are_all_the_completion_tokens_leave_no_output_tokens() -> None:
    assert read_spend(with_reasoning_tokens(5, completion_tokens=5)) == Spend(
        input_tokens=10, output_tokens=0, reasoning_tokens=5, cost_usd=None
    )


def test_more_reasoning_than_completion_tokens_means_they_are_counted_apart_already() -> None:
    assert read_spend(with_reasoning_tokens(80, completion_tokens=50)) == Spend(
        input_tokens=10, output_tokens=50, reasoning_tokens=80, cost_usd=None
    )


@pytest.mark.parametrize("reasoning_tokens", [-5, "20", None, 2.5], ids=str)
def test_a_reasoning_count_that_is_not_a_natural_number_counts_as_no_reasoning_tokens(
    reasoning_tokens: object,
) -> None:
    assert read_spend(with_reasoning_tokens(reasoning_tokens)) == Spend(
        input_tokens=10, output_tokens=50, reasoning_tokens=0, cost_usd=None
    )


@pytest.mark.parametrize("cost", [None, -1.0, float("nan"), "free", True], ids=str)
def test_a_cost_that_a_spend_does_not_accept_becomes_unknown(cost: object) -> None:
    response = litellm_response()
    response.hidden_params["response_cost"] = cost

    assert read_spend(response).cost_usd is None


def test_the_cost_that_litellm_gives_is_kept() -> None:
    assert read_spend(litellm_response(response_cost=0.25)).cost_usd == 0.25


def test_a_response_without_usage_fails_to_be_read() -> None:
    with pytest.raises(ModelFailedError, match=UNREADABLE) as raised:
        read_spend(SimpleNamespace())

    assert isinstance(raised.value.__cause__, AttributeError)


def test_the_finish_reason_is_read_as_litellm_gives_it() -> None:
    assert read_finish_reason(litellm_response(finish_reason="tool_calls")) == "tool_calls"


def test_a_response_without_choices_fails_to_give_a_finish_reason() -> None:
    with pytest.raises(ModelFailedError, match=UNREADABLE) as raised:
        read_finish_reason(SimpleNamespace(choices=[]))

    assert isinstance(raised.value.__cause__, IndexError)


@pytest.mark.parametrize(
    ("finish_reason", "problem"),
    [("length", "cut off by the token limit"), ("content_filter", "withheld by the provider")],
)
def test_a_response_that_was_cut_off_or_withheld_is_not_read(
    finish_reason: str, problem: str
) -> None:
    with pytest.raises(ModelFailedError, match=problem):
        read_message_parts(litellm_response("half", finish_reason=finish_reason))


def test_the_text_comes_before_the_tool_calls_in_the_parts() -> None:
    response = litellm_response("Adding.", tool_calls=[tool_call('{"a": 1}')])

    assert read_message_parts(response) == [
        TextPart(text="Adding."),
        ToolCallPart(tool_call_id="call_1", tool_name="add", arguments={"a": 1}),
    ]


def test_empty_tool_arguments_mean_no_arguments() -> None:
    response = litellm_response(None, tool_calls=[tool_call("")])

    [part] = read_message_parts(response)

    assert isinstance(part, ToolCallPart)
    assert part.arguments == {}


@pytest.mark.parametrize("arguments", ["[1]", '"text"', "3", "null", "{not json"], ids=str)
def test_tool_arguments_that_are_not_a_json_object_fail(arguments: str) -> None:
    response = litellm_response(None, tool_calls=[tool_call(arguments)])

    with pytest.raises(ModelFailedError, match="not a JSON object"):
        read_message_parts(response)


def test_several_tool_calls_become_one_part_each_in_order() -> None:
    calls = [tool_call('{"a": 1}', "call_1"), tool_call('{"a": 2}', "call_2")]

    parts = read_message_parts(litellm_response(None, tool_calls=calls))

    assert [
        (part.tool_call_id, part.arguments) for part in parts if isinstance(part, ToolCallPart)
    ] == [
        ("call_1", {"a": 1}),
        ("call_2", {"a": 2}),
    ]


def test_tool_arguments_that_are_missing_fail() -> None:
    response = litellm_response(None, tool_calls=[tool_call(None)])

    with pytest.raises(ModelFailedError, match=UNREADABLE) as raised:
        read_message_parts(response)

    assert isinstance(raised.value.__cause__, TypeError)


@pytest.mark.parametrize(
    "response",
    [
        litellm_response(None, tool_calls=[litellm_tool_call("c1", None, "{}")]),
        litellm_response(None, tool_calls=[litellm_tool_call(None, "add", "{}")]),
        litellm_response(["not text"]),
    ],
    ids=["name_none", "id_none", "content_not_text"],
)
def test_a_tool_call_without_a_name_or_id_or_a_text_that_is_not_text_fails(
    response: SimpleNamespace,
) -> None:
    with pytest.raises(ModelFailedError, match=UNREADABLE) as raised:
        read_message_parts(response)

    assert isinstance(raised.value.__cause__, ValidationError)


def test_a_response_without_text_or_tool_calls_fails() -> None:
    with pytest.raises(ModelFailedError, match="no text"):
        read_message_parts(litellm_response(""))


@pytest.mark.parametrize(
    ("details", "cache_read_tokens", "cache_write_tokens"),
    [
        (None, 0, 0),
        (SimpleNamespace(cached_tokens=3, cache_write_tokens=2), 3, 2),
        (SimpleNamespace(cached_tokens=None), 0, 0),
        (SimpleNamespace(cached_tokens=-3, cache_write_tokens="2"), 0, 0),
    ],
)
def test_the_cache_tokens_are_read_where_the_provider_gives_a_number(
    details: object, cache_read_tokens: int, cache_write_tokens: int
) -> None:
    usage = SimpleNamespace(
        prompt_tokens=9,
        completion_tokens=1,
        prompt_tokens_details=details,
        completion_tokens_details=None,
    )

    spend = read_spend(litellm_response(usage=usage))

    assert (spend.cache_read_tokens, spend.cache_write_tokens) == (
        cache_read_tokens,
        cache_write_tokens,
    )
