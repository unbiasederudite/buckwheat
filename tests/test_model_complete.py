"""Tests of a Model call: the request, the reply and its Spend."""

from types import SimpleNamespace

import pytest
from litellm.types.utils import PromptTokensDetailsWrapper
from litellm.types.utils import Usage as LiteLLMUsage

from buckwheat.exceptions import ModelFailedError
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from buckwheat.model.spend import Spend
from buckwheat.tools.base import Tool
from fakes import (
    by_model,
    costs,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    tokens,
    usages,
    without_ids,
)


def user_message(text: str) -> Message:
    return Message(role="user", parts=[TextPart(text=text)])


async def complete(
    model: Model,
    method: str,
    messages: list[Message],
    tools: dict[str, Tool] | None = None,
    completion_runner: CompletionRunner | None = None,
) -> Message:
    completion_runner = CompletionRunner() if completion_runner is None else completion_runner
    request = CompletionRequest(model, "Be brief.", messages, tools or {})
    if method == "complete":
        return completion_runner.run(request).message
    return (await completion_runner.arun(request)).message


async def spend_of(model: Model, method: str, messages: list[Message]) -> dict[str, Spend]:
    """Get what one call of the Model recorded in its ledger, by answering model id."""
    completion_runner = CompletionRunner()
    await complete(model, method, messages, completion_runner=completion_runner)
    return by_model(completion_runner)


def add_tools() -> dict[str, Tool]:
    return {"add": Tool.registry.build({"type": "python", "function": "tool_samples:add"})}


async def test_the_reply_usage_and_cost_come_from_the_litellm_completion(method: str) -> None:
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "Hello there"})

    completion_runner = CompletionRunner()

    reply = await complete(model, method, [user_message("hi")], completion_runner=completion_runner)

    assert without_ids([reply]) == without_ids(
        [Message(role="assistant", parts=[TextPart(text="Hello there")])]
    )
    [(model_id, spend)] = by_model(completion_runner).items()
    assert model_id == "gpt-4o"
    assert tokens(spend) == (10, 20)
    assert spend.cost_usd == pytest.approx(10 * 2.5e-6 + 20 * 1e-5)


async def test_request_carries_instructions_then_history_and_the_models_litellm_params(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"temperature": 0.2})
    messages = [
        user_message("hi"),
        Message(role="assistant", parts=[TextPart(text="hello"), TextPart(text=" there")]),
        user_message("again"),
    ]

    completion_runner = CompletionRunner()

    await complete(model, method, messages, completion_runner=completion_runner)

    assert calls == [
        {
            "model": "openai/gpt-4o",
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello there"},
                {"role": "user", "content": "again"},
            ],
        }
    ]
    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


@pytest.mark.parametrize("content", [None, ""], ids=["null", "empty_string"])
async def test_a_reply_without_text_fails_but_keeps_the_tokens_it_cost(
    monkeypatch: pytest.MonkeyPatch, method: str, content: str | None
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response(content))
    model = Model(litellm_id="openai/gpt-4o")

    with pytest.raises(ModelFailedError, match="Cannot read response: no text"):
        await complete(model, method, [user_message("hi")], completion_runner=completion_runner)

    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


@pytest.mark.parametrize(
    ("finish_reason", "problem"),
    [
        ("length", "cut off by the token limit"),
        ("content_filter", "withheld by the provider"),
    ],
)
async def test_a_reply_that_is_cut_off_or_withheld_fails_but_keeps_the_tokens_it_cost(
    monkeypatch: pytest.MonkeyPatch, method: str, finish_reason: str, problem: str
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("half an answ", finish_reason=finish_reason))
    model = Model(litellm_id="openai/gpt-4o")

    with pytest.raises(ModelFailedError, match=f"Cannot read response: {problem}") as error:
        await complete(model, method, [user_message("hi")], completion_runner=completion_runner)

    assert "half an answ" not in str(error.value)
    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


async def test_a_cut_off_reply_fails_even_when_it_holds_a_complete_tool_call(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    call = litellm_tool_call("c1", "add", '{"a": 1, "b": 2}')
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=[call], finish_reason="length"))

    with pytest.raises(ModelFailedError, match="cut off by the token limit"):
        await complete(Model(litellm_id="openai/gpt-4o"), method, [user_message("hi")])


@pytest.mark.parametrize("finish_reason", ["stop", "tool_calls", "function_call", "weird"])
async def test_any_other_finish_reason_is_accepted(
    monkeypatch: pytest.MonkeyPatch, method: str, finish_reason: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("fine", finish_reason=finish_reason))

    reply = await complete(Model(litellm_id="openai/gpt-4o"), method, [user_message("hi")])

    assert reply.text == "fine"


async def test_the_request_describes_the_tools_to_the_model(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    tools = add_tools()

    await complete(Model(litellm_id="openai/gpt-4o"), method, [user_message("hi")], tools)

    assert calls[0]["_skip_mcp_handler"] is True
    assert calls[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": tools["add"].description,
                "parameters": tools["add"].input_schema,
            },
        }
    ]


async def test_tool_calls_and_results_in_the_history_are_sent_in_litellm_format(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    messages = [
        user_message("add"),
        Message(
            role="assistant",
            parts=[
                TextPart(text="Adding."),
                ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 2, "b": 3}),
            ],
        ),
        Message(role="tool", parts=[ToolResultPart(tool_call_id="c1", text="5")]),
    ]

    await complete(Model(litellm_id="openai/gpt-4o"), method, messages)

    assert calls[0]["messages"][2:] == [
        {
            "role": "assistant",
            "content": "Adding.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a":2,"b":3}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "5"},
    ]


async def test_an_assistant_message_with_only_tool_calls_is_sent_without_content(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    one = ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 1, "b": 1})
    two = ToolCallPart(tool_call_id="c2", tool_name="add", arguments={"a": 2, "b": 2})
    messages = [
        user_message("add"),
        Message(role="assistant", parts=[one]),
        Message(role="assistant", parts=[two]),
    ]

    await complete(Model(litellm_id="openai/gpt-4o"), method, messages)

    # An empty string would make LiteLLM put a placeholder text in some providers' requests.
    [_, _, joined] = calls[0]["messages"]
    assert joined["content"] is None
    assert [call["id"] for call in joined["tool_calls"]] == ["c1", "c2"]


async def test_a_single_assistant_message_with_only_a_tool_call_is_sent_without_content(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    call = ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 1, "b": 1})
    messages = [user_message("add"), Message(role="assistant", parts=[call])]

    await complete(Model(litellm_id="openai/gpt-4o"), method, messages)

    assert calls[0]["messages"][2]["content"] is None


async def test_user_messages_in_a_row_are_sent_as_one_message(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    messages = [
        user_message("<conversation_summary>\nThey met.\n</conversation_summary>"),
        user_message("What next?"),
        Message(role="assistant", parts=[TextPart(text="Dinner.")]),
        user_message("Where?"),
    ]

    await complete(Model(litellm_id="openai/gpt-4o"), method, messages)

    assert calls[0]["messages"][1:] == [
        {
            "role": "user",
            "content": "<conversation_summary>\nThey met.\n</conversation_summary>\n\nWhat next?",
        },
        {"role": "assistant", "content": "Dinner."},
        {"role": "user", "content": "Where?"},
    ]


async def test_assistant_messages_in_a_row_are_sent_as_one_message(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    first = ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 1, "b": 1})
    second = ToolCallPart(tool_call_id="c2", tool_name="add", arguments={"a": 2, "b": 2})
    messages = [
        user_message("add"),
        Message(role="assistant", parts=[TextPart(text="My plan.")]),
        Message(role="assistant", parts=[first]),
        Message(role="assistant", parts=[TextPart(text="And one more."), second]),
        Message(role="tool", parts=[ToolResultPart(tool_call_id="c1", text="2")]),
        Message(role="tool", parts=[ToolResultPart(tool_call_id="c2", text="4")]),
    ]

    await complete(Model(litellm_id="openai/gpt-4o"), method, messages)

    [_, _, joined, *results] = calls[0]["messages"]
    assert joined["role"] == "assistant"
    assert joined["content"] == "My plan.\n\nAnd one more."
    assert [call["id"] for call in joined["tool_calls"]] == ["c1", "c2"]
    assert [result["role"] for result in results] == ["tool", "tool"]


async def test_tool_results_in_a_row_stay_separate_messages(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    calls_made: list[TextPart | ToolCallPart | ToolResultPart] = [
        ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 1, "b": 1}),
        ToolCallPart(tool_call_id="c2", tool_name="add", arguments={"a": 2, "b": 2}),
    ]
    messages = [
        user_message("add"),
        Message(role="assistant", parts=calls_made),
        Message(role="tool", parts=[ToolResultPart(tool_call_id="c1", text="2")]),
        Message(role="tool", parts=[ToolResultPart(tool_call_id="c2", text="4")]),
    ]

    await complete(Model(litellm_id="openai/gpt-4o"), method, messages)

    assert [m["role"] for m in calls[0]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]


async def test_a_request_without_tools_does_not_mention_tools_or_litellms_mcp_handler(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)

    await complete(Model(litellm_id="openai/gpt-4o"), method, [user_message("hi")])

    assert "tools" not in calls[0]
    assert "_skip_mcp_handler" not in calls[0]


async def test_a_reply_with_tool_calls_becomes_tool_call_parts(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    tool_calls = [litellm_tool_call("c1", "add", '{"a": 2, "b": 3}')]
    fake_litellm(monkeypatch, litellm_response("Adding.", tool_calls=tool_calls))

    reply = await complete(Model(litellm_id="openai/gpt-4o"), method, [])

    assert reply.parts == [
        TextPart(text="Adding."),
        ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 2, "b": 3}),
    ]


async def test_a_reply_with_only_tool_calls_is_a_reply(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    tool_calls = [litellm_tool_call("c1", "add", "{}")]
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=tool_calls))

    reply = await complete(Model(litellm_id="openai/gpt-4o"), method, [])

    assert reply.parts == [ToolCallPart(tool_call_id="c1", tool_name="add", arguments={})]


async def test_a_tool_call_with_an_empty_string_for_arguments_has_no_arguments(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    tool_calls = [litellm_tool_call("c1", "add", "")]
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=tool_calls))

    reply = await complete(Model(litellm_id="openai/gpt-4o"), method, [])

    assert reply.parts == [ToolCallPart(tool_call_id="c1", tool_name="add", arguments={})]


@pytest.mark.parametrize("arguments", ["not json", "[1, 2]"], ids=["invalid_json", "not_an_object"])
async def test_tool_call_arguments_that_are_not_a_json_object_fail_but_keep_the_tokens(
    monkeypatch: pytest.MonkeyPatch, method: str, arguments: str
) -> None:
    completion_runner = CompletionRunner()
    tool_calls = [litellm_tool_call("c1", "MARKER-tool-name", arguments)]
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=tool_calls))

    with pytest.raises(ModelFailedError) as raised:
        await complete(
            Model(litellm_id="openai/gpt-4o"), method, [], completion_runner=completion_runner
        )

    assert (
        str(raised.value)
        == "Cannot read response: the arguments of a tool call are not a JSON object"
    )

    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


@pytest.mark.parametrize(
    ("responded_model", "expected"),
    [
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini-2024-07-18"),
        ("openai/gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        ("fireworks_ai/accounts/fireworks/models/llama-v3", "llama-v3"),
        ("azure_ai/gpt-4o", "gpt-4o"),
        ("azure_ai/azure_ai/gpt-4o", "gpt-4o"),
        ("anthropic.claude-3-haiku-20240307-v1:0", "anthropic.claude-3-haiku-20240307-v1:0"),
        ("ft:gpt-4o-2024-08-06:org::abc", "ft:gpt-4o-2024-08-06:org::abc"),
        ("models/", "models/"),
        (None, "gpt-4o"),
        ("", "gpt-4o"),
    ],
    ids=[
        "plain_name",
        "provider_prefix_is_dropped",
        "several_segments_keep_the_last",
        "azure_router_prefix",
        "doubled_prefix",
        "dotted_bedrock_name",
        "fine_tuned_name",
        "nothing_after_the_slash_keeps_the_whole_name",
        "no_model_named_falls_back_to_the_requested_name",
        "empty_model_falls_back_to_the_requested_name",
    ],
)
async def test_the_ledger_names_the_model_that_answered_without_any_provider_prefix(
    monkeypatch: pytest.MonkeyPatch, method: str, responded_model: str | None, expected: str
) -> None:
    fake_litellm(monkeypatch, litellm_response(responded_model=responded_model))

    spend = await spend_of(Model(litellm_id="openai/gpt-4o"), method, [])

    assert list(spend) == [expected]


@pytest.mark.parametrize(
    "details",
    [
        PromptTokensDetailsWrapper(cached_tokens=40),
        PromptTokensDetailsWrapper(cached_tokens=90, cache_creation_tokens=60),
        None,
    ],
    ids=["cache_read", "counts_that_do_not_fit_the_input", "no_details"],
)
async def test_cache_details_in_the_usage_do_not_matter_only_input_and_output_are_read(
    monkeypatch: pytest.MonkeyPatch, method: str, details: PromptTokensDetailsWrapper | None
) -> None:
    usage = LiteLLMUsage(
        prompt_tokens=100, completion_tokens=20, total_tokens=120, prompt_tokens_details=details
    )
    fake_litellm(monkeypatch, litellm_response("fine", usage=usage))

    model = Model(litellm_id="openai/gpt-4o")

    spend = await spend_of(model, method, [])

    assert usages(spend) == {"gpt-4o": (100, 20)}


def reply_with_empty_choices() -> SimpleNamespace:
    reply = litellm_response("x")
    reply.choices = []
    return reply


@pytest.mark.parametrize(
    ("reply", "error_type"),
    [
        (litellm_response(None, tool_calls=[litellm_tool_call("c1", "add", None)]), "TypeError"),
        (
            litellm_response(None, tool_calls=[litellm_tool_call("c1", None, "{}")]),
            "ValidationError",
        ),
        (
            litellm_response(None, tool_calls=[litellm_tool_call(None, "add", "{}")]),
            "ValidationError",
        ),
        (reply_with_empty_choices(), "IndexError"),
        (litellm_response(["not text"]), "ValidationError"),
    ],
    ids=["arguments_none", "name_none", "id_none", "no_choices", "content_not_text"],
)
async def test_a_reply_that_cannot_be_read_fails_naming_the_error_type_but_keeps_the_tokens(
    monkeypatch: pytest.MonkeyPatch, method: str, reply: SimpleNamespace, error_type: str
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, reply)

    with pytest.raises(ModelFailedError) as e:
        await complete(
            Model(litellm_id="openai/gpt-4o"), method, [], completion_runner=completion_runner
        )

    assert str(e.value) == f"Cannot read response (Caused by {error_type})"
    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


async def test_a_reply_without_readable_token_counts_fails_with_no_tokens_to_keep(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    completion_runner = CompletionRunner()
    usage = SimpleNamespace(
        prompt_tokens=None,
        completion_tokens=3,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )
    fake_litellm(monkeypatch, litellm_response("x", usage=usage))

    with pytest.raises(
        ModelFailedError, match=r"Cannot read response \(Caused by ValidationError\)"
    ):
        await complete(
            Model(litellm_id="openai/gpt-4o"), method, [], completion_runner=completion_runner
        )

    assert usages(by_model(completion_runner)) == {}


async def test_the_ledger_records_the_cost_litellm_calculated(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response(response_cost=0.0003))

    spend = await spend_of(Model(litellm_id="openai/gpt-4o"), method, [])

    assert costs(spend) == {"gpt-4o": 0.0003}


@pytest.mark.parametrize("response_cost", [0, 0.0], ids=["int", "float"])
async def test_a_cost_of_zero_is_a_known_cost_not_an_unknown_one(
    monkeypatch: pytest.MonkeyPatch, method: str, response_cost: float
) -> None:
    fake_litellm(monkeypatch, litellm_response(response_cost=response_cost))

    spend = await spend_of(Model(litellm_id="openai/gpt-4o"), method, [])

    assert costs(spend) == {"gpt-4o": 0.0}


@pytest.mark.parametrize("response_cost", [None, -1.0, float("nan"), "free", True], ids=str)
async def test_a_cost_litellm_could_not_calculate_is_unknown(
    monkeypatch: pytest.MonkeyPatch, method: str, response_cost: object
) -> None:
    reply = litellm_response()
    reply.hidden_params["response_cost"] = response_cost
    fake_litellm(monkeypatch, reply)

    spend = await spend_of(Model(litellm_id="openai/gpt-4o"), method, [])

    assert costs(spend) == {"gpt-4o": None}


async def test_a_failed_reply_keeps_the_cost_of_the_tokens_it_cost(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response(None, response_cost=0.0003))

    with pytest.raises(ModelFailedError, match="Cannot read response: no text"):
        await complete(
            Model(litellm_id="openai/gpt-4o"), method, [], completion_runner=completion_runner
        )

    assert costs(by_model(completion_runner)) == {"gpt-4o": 0.0003}


async def test_litellm_prices_a_call_from_its_price_table_and_a_model_it_does_not_know_is_unknown(
    method: str,
) -> None:
    known = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "hi"})
    unknown = Model(litellm_id="openai/not-in-the-table", litellm_params={"mock_response": "hi"})

    known_spend = await spend_of(known, method, [])
    unknown_spend = await spend_of(unknown, method, [])

    assert known_spend["gpt-4o"].cost_usd == pytest.approx(10 * 2.5e-6 + 20 * 1e-5)
    assert unknown_spend["not-in-the-table"].cost_usd is None


async def test_custom_prices_in_the_litellm_params_price_the_call(method: str) -> None:
    # LiteLLM keeps the prices of a call for the rest of the process, so this id is used only here.
    params = {"mock_response": "hi", "input_cost_per_token": 1e-6, "output_cost_per_token": 3e-6}
    model = Model(litellm_id="openai/my-local-llama", litellm_params=params)

    spend = await spend_of(model, method, [])

    assert spend["my-local-llama"].cost_usd == pytest.approx(10 * 1e-6 + 20 * 3e-6)


async def test_a_reply_without_usage_fails_naming_the_error_type_with_no_tokens_to_keep(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    completion_runner = CompletionRunner()
    reply = litellm_response()
    reply.usage = None
    fake_litellm(monkeypatch, reply)

    with pytest.raises(
        ModelFailedError, match=r"Cannot read response \(Caused by AttributeError\)"
    ):
        await complete(
            Model(litellm_id="openai/gpt-4o"), method, [], completion_runner=completion_runner
        )

    assert by_model(completion_runner) == {}


async def test_the_request_keeps_its_own_model_and_messages_whatever_the_params_say(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls = fake_litellm(monkeypatch)
    stray = {"model": "other/model", "messages": [{"role": "user", "content": "hijack"}]}
    model = Model(litellm_id="openai/gpt-4o", litellm_params={**stray, "temperature": 0.2})

    await complete(model, method, [user_message("hi")])

    assert calls[0]["model"] == "openai/gpt-4o"
    assert calls[0]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    assert calls[0]["temperature"] == 0.2


async def test_each_reply_has_an_id_that_its_model_call_records(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("one"), litellm_response("two"))
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o")

    first = await complete(model, method, [user_message("hi")], completion_runner=completion_runner)
    second = await complete(
        model, method, [user_message("hi")], completion_runner=completion_runner
    )

    assert first.id is not None
    assert first.id != second.id
    assert [call.message_id for call in completion_runner.model_calls] == [first.id, second.id]


@pytest.mark.parametrize(
    ("completion_tokens", "reasoning_tokens", "expected"),
    [(1000, 900, (100, 900)), (100, 900, (100, 900)), (100, None, (100, 0)), (100, -1, (100, 0))],
    ids=["reported_inside", "reported_outside", "not_reported", "nonsense"],
)
async def test_the_reasoning_tokens_are_counted_apart_from_the_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    completion_tokens: int,
    reasoning_tokens: int | None,
    expected: tuple[int, int],
) -> None:
    usage = SimpleNamespace(
        prompt_tokens=50,
        completion_tokens=completion_tokens,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )
    fake_litellm(monkeypatch, litellm_response(usage=usage))
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o")

    await complete(model, method, [user_message("hi")], completion_runner=completion_runner)

    [call] = completion_runner.model_calls
    spend = call.spend
    assert (spend.output_tokens, spend.reasoning_tokens) == expected
