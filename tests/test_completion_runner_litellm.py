"""A CompletionRunner calls LiteLLM: the request, the reply it reads, and the calls it records."""

import pytest

import tool_samples
from buckwheat.exceptions import ModelFailedError
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from buckwheat.model.spend import Spend
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool
from fakes import (
    by_model,
    costs,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    run_completion,
    tokens_by_model,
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
    return (await run_completion(completion_runner, request, method)).message


async def spend_of(model: Model, method: str, messages: list[Message]) -> dict[str, Spend]:
    """Get what one call of the Model recorded in its ledger, by answering model id."""
    completion_runner = CompletionRunner()
    await complete(model, method, messages, completion_runner=completion_runner)
    return by_model(completion_runner)


def add_tools() -> dict[str, Tool]:
    return {"add": PythonTool(function=tool_samples.add)}


async def test_a_completion_holds_its_message_and_the_call_that_was_recorded(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    fake_litellm(monkeypatch, litellm_response("one", responded_model="gpt-4o-2024-08-06"))
    completion_runner = CompletionRunner()
    request = CompletionRequest(
        Model(litellm_id="openai/gpt-4o"), "Be brief.", [user_message("hi")]
    )

    completion = await run_completion(completion_runner, request, method)

    assert completion.message.text == "one"
    assert completion.call.message_id == completion.message.id
    assert completion.call.model_id == "gpt-4o-2024-08-06"
    assert completion_runner.model_calls == [completion.call]


async def test_the_reply_and_its_model_come_from_the_litellm_completion(
    method: str,
) -> None:
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "Hello there"})

    completion_runner = CompletionRunner()
    reply = await complete(model, method, [user_message("hi")], completion_runner=completion_runner)

    assert without_ids([reply]) == without_ids(
        [Message(role="assistant", parts=[TextPart(text="Hello there")])]
    )
    assert list(by_model(completion_runner)) == ["gpt-4o"]


async def test_request_carries_instructions_then_messages_and_the_models_litellm_params(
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

    [sent] = calls
    assert (sent["model"], sent["temperature"]) == ("openai/gpt-4o", 0.2)
    assert sent["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello there"},
        {"role": "user", "content": "again"},
    ]
    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


@pytest.mark.parametrize("content", [None, ""], ids=["null", "empty_string"])
async def test_a_reply_without_text_fails_but_keeps_the_tokens_it_cost(
    monkeypatch: pytest.MonkeyPatch, method: str, content: str | None
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response(content))
    model = Model(litellm_id="openai/gpt-4o")

    with pytest.raises(ModelFailedError, match="Cannot read response: no text"):
        await complete(model, method, [user_message("hi")], completion_runner=completion_runner)

    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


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


async def test_tool_calls_and_results_in_the_messages_are_sent_in_litellm_format(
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


@pytest.mark.parametrize(
    ("responded_model", "expected"),
    [
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini-2024-07-18"),
        ("openai/gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        ("fireworks_ai/accounts/fireworks/models/llama-v3", "llama-v3"),
        ("models/", "models/"),
        (None, "gpt-4o"),
        ("", "gpt-4o"),
    ],
    ids=[
        "plain_name",
        "provider_prefix_is_dropped",
        "several_segments_keep_the_last",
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


async def test_a_reply_that_cannot_be_read_fails_naming_the_error_type_but_keeps_the_tokens(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    completion_runner = CompletionRunner()
    call = litellm_tool_call("c1", "add", None)
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=[call]))

    with pytest.raises(ModelFailedError) as e:
        await complete(
            Model(litellm_id="openai/gpt-4o"), method, [], completion_runner=completion_runner
        )

    assert str(e.value) == "Cannot read response"
    assert type(e.value.__cause__).__name__ == "TypeError"
    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


@pytest.mark.parametrize("response_cost", [0, 0.0], ids=["int", "float"])
async def test_a_cost_of_zero_is_a_known_cost_not_an_unknown_one(
    monkeypatch: pytest.MonkeyPatch, method: str, response_cost: float
) -> None:
    fake_litellm(monkeypatch, litellm_response(response_cost=response_cost))

    spend = await spend_of(Model(litellm_id="openai/gpt-4o"), method, [])

    assert costs(spend) == {"gpt-4o": 0.0}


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

    assert first.id
    assert first.id != second.id
    assert [call.message_id for call in completion_runner.model_calls] == [first.id, second.id]
