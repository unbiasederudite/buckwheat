"""A LangGraphAgent runs the graph its entrypoint builds, through its chat model."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from litellm.exceptions import AuthenticationError
from pydantic import ValidationError

import sample_graphs
from buckwheat.agents.langgraph import ModelChat
from buckwheat.exceptions import AgentFailedError, ModelFailedError, TurnFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRunner, Model
from fakes import (
    by_model,
    fake_litellm,
    litellm_response,
    make_session,
    tokens_by_model,
    without_ids,
)
from sample_graphs import make_langgraph_agent

UNUSED_MODEL = Model(litellm_id="x/y")
TWO_STEPS = sample_graphs.build_two_steps


def message(role: str, text: str) -> Message:
    return Message(role=role, parts=[TextPart(text=text)])  # type: ignore[arg-type]


async def test_response_messages_and_spend_come_from_the_graph_the_entrypoint_builds() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "Hello there"})

    response_messages = await make_langgraph_agent().run(
        completion_runner, model, [message("user", "hi")]
    )

    assert without_ids(response_messages) == without_ids([message("assistant", "Hello there")])
    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_request_carries_instructions_then_all_the_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    requests = fake_litellm(monkeypatch)
    model = Model(litellm_id="openai/gpt-4o")
    messages = [message("user", "hi"), message("assistant", "hello"), message("user", "again")]

    await make_langgraph_agent().run(completion_runner, model, messages)

    assert [request["messages"] for request in requests] == [
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ]
    ]


async def test_a_graph_with_two_model_calls_replies_with_both_and_counts_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    requests = fake_litellm(
        monkeypatch,
        litellm_response("add 2 and 2", prompt_tokens=7, completion_tokens=1),
        litellm_response("4", prompt_tokens=11, completion_tokens=1),
    )
    agent = make_langgraph_agent(TWO_STEPS)
    model = Model(litellm_id="openai/gpt-4o")

    response_messages = await agent.run(
        completion_runner, model, [message("user", "what is 2 + 2?")]
    )

    first, second = (request["messages"] for request in requests)
    assert without_ids(response_messages) == without_ids(
        [
            message("assistant", "add 2 and 2"),
            message("assistant", "4"),
        ]
    )
    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (18, 2)}
    assert first[0]["content"] == "Be brief. Think step by step and write down your reasoning."
    assert second[0]["content"] == (
        "Be brief. Use the reasoning above and give only the final answer."
    )
    assert second[1:] == [
        {"role": "user", "content": "what is 2 + 2?"},
        {"role": "assistant", "content": "add 2 and 2"},
    ]


async def test_the_next_turn_sends_every_reply_of_the_earlier_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(
        monkeypatch,
        litellm_response("add 2 and 2"),
        litellm_response("4"),
        litellm_response("add 4 and 1"),
        litellm_response("5"),
    )
    session = await make_session(make_langgraph_agent(TWO_STEPS))

    await session.run_turn("what is 2 + 2?")
    await session.run_turn("and one more?")

    assert requests[2]["messages"][1:] == [
        {"role": "user", "content": "what is 2 + 2?"},
        {"role": "assistant", "content": "add 2 and 2\n\n4"},
        {"role": "user", "content": "and one more?"},
    ]


async def test_user_and_system_messages_that_a_node_adds_are_not_part_of_the_response() -> None:
    agent = make_langgraph_agent(sample_graphs.build_adds_other_roles)

    response_messages = await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])

    assert without_ids(response_messages) == without_ids([message("assistant", "the reply")])


async def test_a_check_after_the_answer_does_not_set_the_context_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(
        monkeypatch,
        litellm_response("Hello.", prompt_tokens=800, completion_tokens=20),
        litellm_response("yes", prompt_tokens=15, completion_tokens=1),
    )
    session = await make_session(make_langgraph_agent(sample_graphs.build_answers_then_checks))

    turn = await session.run_turn("hi")

    answer_call, check_call = turn.model_calls
    assert turn.response_messages[-1].id == answer_call.message_id != check_call.message_id
    assert (await session.get_conversation()).context_size == 820


async def test_a_reply_that_the_graph_gives_no_id_gets_one() -> None:
    agent = make_langgraph_agent(sample_graphs.build_without_message_ids)

    [reply] = await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])

    assert reply.id
    assert reply.text == "the reply"


def test_an_entrypoint_that_is_not_callable_is_rejected() -> None:
    with pytest.raises(ValidationError, match=r"entrypoint\s+Input should be callable"):
        make_langgraph_agent(sample_graphs.NOT_CALLABLE)  # type: ignore[arg-type]


async def test_an_entrypoint_that_raises_while_building_the_graph_fails_the_run() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_raises)

    with pytest.raises(AgentFailedError) as raised:
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])

    # the text of a script is not public, but the cause keeps it for the developer
    assert str(raised.value) == "Cannot run entrypoint"
    assert str(raised.value.__cause__) == "script bug"


async def test_an_error_of_the_package_from_the_entrypoint_is_not_wrapped() -> None:
    agent = make_langgraph_agent(sample_graphs.build_raises_a_package_error)

    with pytest.raises(ModelFailedError, match=r"^own error$"):
        await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])


async def test_an_error_of_the_package_raised_while_the_graph_runs_is_not_wrapped() -> None:
    agent = make_langgraph_agent(sample_graphs.build_node_raises_a_package_error)

    with pytest.raises(ModelFailedError, match=r"^own error"):
        await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])


async def test_an_entrypoint_that_does_not_return_a_compiled_graph_fails_the_turn() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_not_a_graph)

    with pytest.raises(AgentFailedError, match=r"Cannot run entrypoint: it returned int, not a"):
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])


async def test_the_reply_is_found_even_when_the_graph_removes_input_messages() -> None:
    completion_runner = CompletionRunner()
    messages = [message("user", "one"), message("assistant", "two"), message("user", "three")]

    agent = make_langgraph_agent(sample_graphs.build_trimming)

    response_messages = await agent.run(completion_runner, UNUSED_MODEL, messages)

    assert without_ids(response_messages) == without_ids([message("assistant", "the reply")])


async def test_an_ai_message_without_text_or_tool_calls_becomes_one_empty_text_part() -> None:
    agent = make_langgraph_agent(sample_graphs.build_empty_reply)

    [reply] = await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])

    assert reply.parts == [TextPart(text="")]


async def test_a_graph_whose_output_has_no_messages_list_fails_the_turn() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_without_messages)

    with pytest.raises(AgentFailedError, match="Cannot run graph: its output has no 'messages'"):
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])


def test_the_chat_model_rejects_unknown_fields_without_echoing_their_values() -> None:
    with pytest.raises(ValidationError, match="typo") as raised:
        ModelChat(
            completion_runner=CompletionRunner(),
            model=UNUSED_MODEL,
            instructions="Be brief.",
            typo="sk-NOT-TO-BE-SHOWN",
        )  # type: ignore[call-arg]

    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


def test_the_chat_model_can_be_called_synchronously() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "hi there"})
    chat = ModelChat(completion_runner=completion_runner, model=model, instructions="Be brief.")

    reply = chat.invoke("hi")

    assert reply.content == "hi there"
    assert list(by_model(completion_runner)) == ["gpt-4o"]


def test_parallel_synchronous_calls_are_all_counted() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    chat = ModelChat(completion_runner=completion_runner, model=model, instructions="Be brief.")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: chat.invoke("hi"), range(32)))

    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (320, 640)}


def test_a_global_langchain_cache_never_answers_for_the_chat_model() -> None:
    completion_runner = CompletionRunner()
    small = Model(litellm_id="openai/gpt-4o-mini", litellm_params={"mock_response": "small"})
    large = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "large"})
    set_llm_cache(InMemoryCache())
    try:
        first = ModelChat(
            completion_runner=completion_runner,
            model=small,
            instructions="Be brief.",
        )
        second = ModelChat(
            completion_runner=completion_runner,
            model=large,
            instructions="Be brief.",
        )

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
    chat = ModelChat(
        completion_runner=completion_runner,
        model=Model(litellm_id="openai/gpt-4o"),
        instructions="Be brief.",
    )

    await chat.ainvoke("hi", stop=["END"])
    chat.invoke("hi", stop=["END"])
    await chat.ainvoke("hi")

    assert [request.get("stop") for request in requests] == [["END"], ["END"], None]


async def test_a_per_call_argument_the_chat_model_cannot_apply_is_rejected() -> None:
    completion_runner = CompletionRunner()
    chat = ModelChat(
        completion_runner=completion_runner,
        model=Model(litellm_id="openai/gpt-4o"),
        instructions="Be brief.",
    )
    expected = r"Cannot call the chat model: unsupported arguments \(temperature\)$"

    with pytest.raises(AgentFailedError, match=expected):
        await chat.ainvoke("hi", temperature=0.3)
    with pytest.raises(AgentFailedError, match=expected):
        chat.invoke("hi", temperature=0.3)


async def test_a_tool_choice_given_to_bind_tools_is_rejected_when_the_chat_model_is_called() -> (
    None
):
    completion_runner = CompletionRunner()
    chat = ModelChat(
        completion_runner=completion_runner,
        model=Model(litellm_id="openai/gpt-4o"),
        instructions="Be brief.",
    )
    bound = chat.bind_tools([], tool_choice="required")

    with pytest.raises(AgentFailedError, match=r"unsupported arguments \(tool_choice\)"):
        await bound.ainvoke("hi")


async def test_a_node_written_the_common_sync_way_gets_its_reply_and_tokens() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "sync ok"})
    agent = make_langgraph_agent(sample_graphs.build_single_sync)

    response_messages = await agent.run(completion_runner, model, [message("user", "hi")])

    assert without_ids(response_messages) == without_ids([message("assistant", "sync ok")])
    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_a_node_that_fails_after_a_model_call_keeps_the_tokens_it_spent() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent(sample_graphs.build_fails_after_a_call)

    with pytest.raises(AgentFailedError, match=r"^Cannot run graph$"):
        await agent.run(completion_runner, model, [message("user", "hi")])

    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_a_graph_that_calls_the_model_but_adds_no_message_still_reports_its_tokens() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent(sample_graphs.build_calls_but_adds_nothing)

    with pytest.raises(AgentFailedError, match="it added no AI message"):
        await agent.run(completion_runner, model, [message("user", "hi")])

    assert tokens_by_model(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_a_graph_that_adds_no_message_fails_even_when_the_input_has_an_ai_message() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_silent)
    messages = [message("user", "hi"), message("assistant", "hello"), message("user", "again")]

    with pytest.raises(AgentFailedError, match="Cannot run graph: it added no AI message"):
        await agent.run(completion_runner, UNUSED_MODEL, messages)


async def test_the_agents_model_params_reach_the_request_over_the_models_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch)
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"temperature": 1.0, "timeout": 30})
    agent = make_langgraph_agent(model_params={"temperature": 0.1})
    session = await make_session(agent.model_copy(update={"model": model}))

    await session.run_turn("hi")

    assert [(r["model"], r["temperature"], r["timeout"]) for r in requests] == [
        ("openai/gpt-4o", 0.1, 30)
    ]


async def test_provider_error_fails_the_turn_and_leaves_the_conversation_unchanged() -> None:
    refusal = AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o")
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": refusal})
    session = await make_session(make_langgraph_agent().model_copy(update={"model": model}))

    with pytest.raises(TurnFailedError, match=r"^Cannot run turn$") as raised:
        await session.run_turn("hi")

    assert "bad key" not in str(raised.value)
    assert "bad key" in str(raised.value.__cause__.__cause__)  # type: ignore[union-attr]

    assert await session.get_messages() == []


@pytest.mark.parametrize(
    "entrypoint",
    [sample_graphs.build_without_parameters, max, sample_graphs.build_with_two_required_options],
)
def test_a_graph_factory_that_cannot_take_the_chat_model_is_rejected_at_creation(
    entrypoint: Callable[..., Any],
) -> None:
    with pytest.raises(ValidationError, match=r"Invalid 'entrypoint': .* cannot be called"):
        make_langgraph_agent(entrypoint)
