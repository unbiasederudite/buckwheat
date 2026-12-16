"""A LangChainModel calls a Model in the running Turn."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from pydantic import ValidationError

import tool_samples
from buckwheat.agents.langchain_adapter.langchain_model import LangChainModel
from buckwheat.agents.langchain_adapter.langchain_tool import LangChainTool
from buckwheat.exceptions import AgentFailedError
from buckwheat.model import CompletionRunner, Model
from buckwheat.tools.python import PythonTool
from fakes import by_model, fake_litellm, in_turn, litellm_response, tokens_by_model

UNUSED_MODEL = Model(litellm_id="x/y")


def add_word(word: str) -> str:
    """Add a word."""
    return word


def test_the_chat_model_rejects_unknown_fields_without_echoing_their_values() -> None:
    with pytest.raises(ValidationError, match="typo") as raised:
        LangChainModel(UNUSED_MODEL, typo="sk-NOT-TO-BE-SHOWN")

    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


def test_the_chat_model_can_be_called_synchronously() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "hi there"})
    chat = LangChainModel(model)

    with in_turn(completion_runner):
        reply = chat.invoke("hi")

    assert reply.content == "hi there"
    assert list(by_model(completion_runner)) == ["gpt-4o"]


def test_parallel_synchronous_calls_are_all_counted() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    chat = LangChainModel(model)

    with in_turn(completion_runner), ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(copy_context().run, chat.invoke, "hi") for _ in range(32)]
        for future in futures:
            future.result()

    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (320, 640)}


def test_a_global_langchain_cache_never_answers_for_the_chat_model() -> None:
    completion_runner = CompletionRunner()
    small = Model(litellm_id="openai/gpt-4o-mini", litellm_params={"mock_response": "small"})
    large = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "large"})
    set_llm_cache(InMemoryCache())
    try:
        first, second = LangChainModel(small), LangChainModel(large)

        with in_turn(completion_runner):
            replies = [
                first.invoke("hi").content,
                second.invoke("hi").content,
                first.invoke("hi").content,
            ]
    finally:
        set_llm_cache(None)

    assert replies == ["small", "large", "small"]
    assert set(by_model(completion_runner)) == {"gpt-4o-mini", "gpt-4o"}
    assert by_model(completion_runner)["gpt-4o-mini"].input_tokens == 20


async def test_stop_sequences_reach_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    completion_runner = CompletionRunner()
    requests = fake_litellm(monkeypatch, litellm_response(), litellm_response(), litellm_response())
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))

    with in_turn(completion_runner):
        await chat.ainvoke("hi", stop=["END"])
        chat.invoke("hi", stop=["END"])
        await chat.ainvoke("hi")

    assert [request.get("stop") for request in requests] == [["END"], ["END"], None]


async def test_a_per_call_argument_the_chat_model_cannot_apply_is_rejected() -> None:
    completion_runner = CompletionRunner()
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))
    expected = (
        r"^Cannot call chat model: unsupported arguments \(temperature\); "
        r"set parameters such as temperature in the 'model_params' of the Agent or the Turn$"
    )

    with in_turn(completion_runner):
        with pytest.raises(AgentFailedError, match=expected):
            await chat.ainvoke("hi", temperature=0.3)
        with pytest.raises(AgentFailedError, match=expected):
            chat.invoke("hi", temperature=0.3)


async def test_only_the_text_blocks_of_a_message_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("ok"))
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))
    image: dict[str, Any] = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"},
    }
    blocks: list[str | dict[str, Any]] = ["plain", {"type": "text", "text": " blocks"}, image]

    with in_turn(CompletionRunner()):
        await chat.ainvoke([HumanMessage(content=blocks)])

    assert requests[0]["messages"][-1] == {"role": "user", "content": "plain blocks"}


async def test_the_reply_carries_the_tokens_and_the_model_that_answered() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})

    with in_turn(completion_runner):
        reply = await LangChainModel(model).ainvoke("hi")

    spend = completion_runner.model_calls[0].spend
    assert reply.usage_metadata == {
        "input_tokens": spend.input_tokens,
        "output_tokens": spend.output_tokens + spend.reasoning_tokens,
        "total_tokens": spend.input_tokens + spend.output_tokens + spend.reasoning_tokens,
        "input_token_details": {"cache_read": 0, "cache_creation": 0},
        "output_token_details": {"reasoning": spend.reasoning_tokens},
    }
    assert reply.response_metadata == {"model_name": "gpt-4o"}


async def test_the_reply_carries_the_cache_tokens_as_langchain_names_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = SimpleNamespace(
        prompt_tokens=20,
        completion_tokens=3,
        prompt_tokens_details=SimpleNamespace(cached_tokens=8, cache_write_tokens=4),
        completion_tokens_details=None,
    )
    fake_litellm(monkeypatch, litellm_response("ok", usage=usage))

    with in_turn(CompletionRunner()):
        reply = await LangChainModel(Model(litellm_id="openai/gpt-4o")).ainvoke("hi")

    assert isinstance(reply, AIMessage)
    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 20  # the cache tokens are part of it
    assert reply.usage_metadata.get("input_token_details") == {
        "cache_read": 8,
        "cache_creation": 4,
    }


@pytest.mark.parametrize("cache", [True, InMemoryCache()])
def test_a_chat_model_cannot_be_given_a_cache(cache: object) -> None:
    with pytest.raises(ValidationError, match="cache"):
        LangChainModel(Model(litellm_id="openai/gpt-4o"), cache=cache)


async def test_another_argument_given_to_bind_tools_fails_when_called() -> None:
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))

    with (
        in_turn(CompletionRunner()),
        pytest.raises(
            AgentFailedError, match=r"Cannot call chat model: unsupported arguments \(a\)"
        ),
    ):
        await chat.bind_tools([], tool_choice="any", a=1).ainvoke("hi")


ADD_BY_NAME = {"type": "function", "function": {"name": "add"}}


@pytest.mark.parametrize(
    ("tool_choice", "sent"),
    [
        ("auto", "auto"),
        ("none", "none"),
        ("required", "required"),
        ("any", "required"),
        ("add", ADD_BY_NAME),
        (ADD_BY_NAME, ADD_BY_NAME),
    ],
)
async def test_a_tool_choice_reaches_the_model_as_litellm_takes_it(
    monkeypatch: pytest.MonkeyPatch, tool_choice: Any, sent: Any
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("ok"))
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))
    bound = chat.bind_tools(
        [LangChainTool(PythonTool(function=tool_samples.add))], tool_choice=tool_choice
    )

    with in_turn(CompletionRunner()):
        await bound.ainvoke("hi")

    assert requests[0]["tool_choice"] == sent


async def test_a_tool_choice_naming_a_tool_that_is_not_bound_fails_before_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch)
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))
    bound = chat.bind_tools(
        [LangChainTool(PythonTool(function=tool_samples.add))], tool_choice="ad"
    )

    with (
        in_turn(CompletionRunner()),
        pytest.raises(AgentFailedError, match=r"'tool_choice' names an unbound tool 'ad'$"),
    ):
        await bound.ainvoke("hi")

    assert requests == []


def test_a_structured_output_request_fails_with_a_clear_error() -> None:
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))

    with pytest.raises(AgentFailedError, match="so structured output is not supported"):
        chat.with_structured_output({"title": "x", "type": "object", "properties": {}})


@pytest.mark.parametrize(
    "other", [tool(add_word), add_word, {"type": "function", "function": {"name": "ping"}}]
)
def test_only_a_tool_of_the_package_can_be_bound(other: Any) -> None:
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))
    ours = LangChainTool(PythonTool(function=tool_samples.add))

    with pytest.raises(AgentFailedError, match=r"^Cannot bind tools: only a LangChainTool"):
        chat.bind_tools([ours, other])


def test_two_tools_with_the_same_name_cannot_be_bound() -> None:
    first = LangChainTool(PythonTool(function=tool_samples.add))
    second = LangChainTool(PythonTool(function=tool_samples.add_async, name="add"))

    with pytest.raises(AgentFailedError, match=r"^Cannot bind tools: Tool 'add' is listed twice$"):
        LangChainModel(Model(litellm_id="openai/gpt-4o")).bind_tools([first, second])


def test_a_chat_model_called_outside_a_turn_fails_with_a_clear_error() -> None:
    with pytest.raises(AgentFailedError, match=r"Cannot call chat model: no Turn is running$"):
        LangChainModel(UNUSED_MODEL).invoke("hi")
