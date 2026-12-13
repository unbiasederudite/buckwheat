"""Tests of the `langgraph` Agent plugin."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from litellm.exceptions import AuthenticationError
from pydantic import ValidationError

import sample_graphs
from buckwheat.agents.langgraph import LangGraphAgent, ModelChat
from buckwheat.exceptions import AgentFailedError, ConfigError, ModelFailedError, TurnFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRunner, Model
from buckwheat.model.spend import Spend
from fakes import (
    SMALL,
    by_model,
    costs,
    fake_litellm,
    litellm_response,
    make_session,
    usages,
    without_ids,
)

UNUSED_MODEL = Model(litellm_id="x/y")
SINGLE = "sample_graphs:build_single"
TWO_STEPS = "sample_graphs:build_two_steps"


def make_langgraph_agent(
    entrypoint: str | Callable[..., Any] = SINGLE, **fields: Any
) -> LangGraphAgent:
    return LangGraphAgent(
        instructions="Be brief.", name="helper", model=SMALL, entrypoint=entrypoint, **fields
    )


def message(role: str, text: str) -> Message:
    return Message(role=role, parts=[TextPart(text=text)])  # type: ignore[arg-type]


async def test_response_messages_and_usage_come_from_the_graph_the_entrypoint_builds() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "Hello there"})

    response_messages = await make_langgraph_agent().run(
        completion_runner, model, [message("user", "hi")]
    )

    assert without_ids(response_messages) == without_ids([message("assistant", "Hello there")])
    assert usages(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_request_carries_instructions_then_the_whole_history(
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
    assert usages(by_model(completion_runner)) == {"gpt-4o": (18, 2)}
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
    agent = make_langgraph_agent("sample_graphs:build_adds_other_roles")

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
    session = await make_session(make_langgraph_agent("sample_graphs:build_answers_then_checks"))

    turn = await session.run_turn("hi")

    answer_call, check_call = turn.model_calls
    assert turn.response_messages[-1].id == answer_call.message_id != check_call.message_id
    assert (await session._stored_session.get_conversation()).context_size == 820


async def test_a_reply_that_the_graph_gives_no_id_gets_one() -> None:
    agent = make_langgraph_agent("sample_graphs:build_without_message_ids")

    [reply] = await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])

    assert reply.id
    assert reply.text == "the reply"


def test_a_langgraph_agent_without_an_entrypoint_is_rejected() -> None:
    with pytest.raises(ValidationError, match=r"entrypoint\s+Field required"):
        LangGraphAgent(instructions="Be brief.", name="helper", model=SMALL)  # type: ignore[call-arg]


def test_check_setup_rejects_an_entrypoint_that_cannot_be_loaded_naming_it() -> None:
    with pytest.raises(ConfigError, match=r"Cannot load 'sample_graphs:nowhere'"):
        make_langgraph_agent("sample_graphs:nowhere").check_setup()


def test_check_setup_rejects_an_entrypoint_that_is_not_callable() -> None:
    with pytest.raises(ConfigError, match=r"Invalid 'entrypoint'.*not callable"):
        make_langgraph_agent("sample_graphs:NOT_CALLABLE").check_setup()


def test_check_setup_accepts_a_loadable_entrypoint() -> None:
    make_langgraph_agent().check_setup()


async def test_an_entrypoint_that_raises_while_building_the_graph_fails_the_run() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent("sample_graphs:build_raises")

    with pytest.raises(AgentFailedError) as raised:
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])

    # the text of a script is not public, but the cause keeps it for the developer
    assert str(raised.value) == "Cannot run graph (Caused by ValueError)"
    assert str(raised.value.__cause__) == "script bug"


async def test_an_entrypoint_that_does_not_return_a_compiled_graph_fails_the_turn() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent("sample_graphs:build_not_a_graph")

    with pytest.raises(AgentFailedError, match=r"Cannot run entrypoint: it returned int, not a"):
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])


async def test_the_reply_is_found_even_when_the_graph_removes_input_messages() -> None:
    completion_runner = CompletionRunner()
    messages = [message("user", "one"), message("assistant", "two"), message("user", "three")]

    agent = make_langgraph_agent("sample_graphs:build_trimming")

    response_messages = await agent.run(completion_runner, UNUSED_MODEL, messages)

    assert without_ids(response_messages) == without_ids([message("assistant", "the reply")])


async def test_a_reply_whose_id_looks_like_an_input_id_is_still_found() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent("sample_graphs:build_reply_with_a_guessable_id")

    response_messages = await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])

    assert without_ids(response_messages) == without_ids([message("assistant", "the reply")])


async def test_a_graph_whose_output_has_no_messages_list_fails_the_turn() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent("sample_graphs:build_without_messages")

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


def test_the_chat_model_can_be_called_synchronously_and_totals_its_tokens() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "hi there"})
    chat = ModelChat(completion_runner=completion_runner, model=model, instructions="Be brief.")

    reply = chat.invoke("hi")

    assert reply.content == "hi there"
    assert usages(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


def test_a_synchronous_call_without_text_keeps_the_tokens_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response(None))
    chat = ModelChat(
        completion_runner=completion_runner,
        model=Model(litellm_id="openai/gpt-4o"),
        instructions="Be brief.",
    )

    with pytest.raises(ModelFailedError, match="no text"):
        chat.invoke("hi")

    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


def test_parallel_synchronous_calls_do_not_lose_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    completion_runner = CompletionRunner()
    add = Spend.__add__

    def slow_add(self: Spend, other: Spend) -> Spend:
        time.sleep(0.001)  # widens the gap between reading the total and writing it back
        return add(self, other)

    monkeypatch.setattr(Spend, "__add__", slow_add)
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    chat = ModelChat(completion_runner=completion_runner, model=model, instructions="Be brief.")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: chat.invoke("hi"), range(32)))

    assert usages(by_model(completion_runner)) == {"gpt-4o": (320, 640)}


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
    requests = fake_litellm(monkeypatch)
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
    agent = make_langgraph_agent("sample_graphs:build_single_sync")

    response_messages = await agent.run(completion_runner, model, [message("user", "hi")])

    assert without_ids(response_messages) == without_ids([message("assistant", "sync ok")])
    assert usages(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_a_node_that_fails_after_a_model_call_keeps_the_tokens_it_spent() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent("sample_graphs:build_fails_after_a_call")

    with pytest.raises(AgentFailedError, match=r"^Cannot run graph \(Caused by RuntimeError\)$"):
        await agent.run(completion_runner, model, [message("user", "hi")])

    assert usages(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_a_failed_turn_is_stored_with_the_tokens_spent_before_the_failure() -> None:
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent("sample_graphs:build_fails_after_a_call")
    session = await make_session(agent.model_copy(update={"model": model}))

    with pytest.raises(TurnFailedError):
        await session.run_turn("hi")

    spent = await session.get_spend()
    assert (spent.input_tokens, spent.output_tokens) == (10, 20)


async def test_a_graph_that_calls_the_model_but_adds_no_message_still_reports_its_tokens() -> None:
    completion_runner = CompletionRunner()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent("sample_graphs:build_calls_but_adds_nothing")

    with pytest.raises(AgentFailedError, match="it added no AI message"):
        await agent.run(completion_runner, model, [message("user", "hi")])

    assert usages(by_model(completion_runner)) == {"gpt-4o": (10, 20)}


async def test_a_reply_without_text_fails_the_turn_with_its_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response(None))
    model = Model(litellm_id="openai/gpt-4o")

    with pytest.raises(
        AgentFailedError,
        match=r"Cannot run graph \(Caused by ModelFailedError: Cannot read response: no text\)",
    ):
        await make_langgraph_agent().run(completion_runner, model, [message("user", "hi")])

    assert usages(by_model(completion_runner)) == {"gpt-4o": (7, 3)}


async def test_a_graph_that_adds_nothing_fails_even_when_the_history_has_an_ai_message() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent("sample_graphs:build_silent")
    messages = [message("user", "hi"), message("assistant", "hello"), message("user", "again")]

    with pytest.raises(AgentFailedError, match="Cannot run graph: it added no AI message"):
        await agent.run(completion_runner, UNUSED_MODEL, messages)


async def test_a_graph_that_adds_no_message_fails_the_turn() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent("sample_graphs:build_silent")

    with pytest.raises(AgentFailedError, match="Cannot run graph: it added no AI message"):
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])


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


async def test_a_param_the_model_does_not_support_fails_the_turn_instead_of_being_dropped() -> None:
    model = Model(litellm_id="openai/o3-mini", litellm_params={"api_base": "http://127.0.0.1:9"})
    agent = make_langgraph_agent(model_params={"temperature": 0.1})
    session = await make_session(agent.model_copy(update={"model": model}))

    with pytest.raises(TurnFailedError, match=r"\(Caused by UnsupportedParamsError\)$") as raised:
        await session.run_turn("hi")

    assert "temperature" in str(raised.value.__cause__.__cause__)  # type: ignore[union-attr]

    assert await session.get_messages() == []


async def test_provider_error_fails_the_turn_and_leaves_history_unchanged() -> None:
    refusal = AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o")
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": refusal})
    session = await make_session(make_langgraph_agent().model_copy(update={"model": model}))

    with pytest.raises(TurnFailedError, match=r"\(Caused by AuthenticationError\)$") as raised:
        await session.run_turn("hi")

    assert "bad key" not in str(raised.value)
    assert "bad key" in str(raised.value.__cause__.__cause__)  # type: ignore[union-attr]

    assert await session.get_messages() == []


async def test_usage_is_reported_by_the_model_that_answered_each_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(
        monkeypatch,
        litellm_response("add", prompt_tokens=7, responded_model="gpt-4o-mini-2024-07-18"),
        litellm_response("4", prompt_tokens=11, responded_model="gpt-4o-2024-08-06"),
    )
    agent = make_langgraph_agent(TWO_STEPS)

    await agent.run(
        completion_runner,
        Model(litellm_id="openai/gpt-4o-mini"),
        [message("user", "2+2")],
    )

    assert usages(by_model(completion_runner)) == {
        "gpt-4o-mini-2024-07-18": (7, 3),
        "gpt-4o-2024-08-06": (11, 3),
    }


async def test_cost_is_reported_by_the_model_that_answered_each_call_and_summed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(
        monkeypatch,
        litellm_response("add", responded_model="gpt-4o-mini", response_cost=0.25),
        litellm_response("4", responded_model="gpt-4o", response_cost=1.0),
    )
    agent = make_langgraph_agent(TWO_STEPS)

    await agent.run(
        completion_runner,
        Model(litellm_id="openai/gpt-4o-mini"),
        [message("user", "2+2")],
    )

    assert costs(by_model(completion_runner)) == {
        "gpt-4o-mini": 0.25,
        "gpt-4o": 1.0,
    }
    assert sum(c or 0.0 for c in costs(by_model(completion_runner)).values()) == 1.25


async def test_calls_of_one_model_add_up_and_an_unknown_cost_makes_that_model_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(
        monkeypatch,
        litellm_response("add", response_cost=0.25),
        litellm_response("4", response_cost=None),
    )
    agent = make_langgraph_agent(TWO_STEPS)

    await agent.run(
        completion_runner,
        Model(litellm_id="openai/gpt-4o"),
        [message("user", "2+2")],
    )

    assert costs(by_model(completion_runner)) == {"gpt-4o": None}


async def test_a_failing_graph_keeps_the_cost_of_the_calls_it_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response("first", response_cost=0.25))
    agent = make_langgraph_agent("sample_graphs:build_fails_after_a_call")

    with pytest.raises(AgentFailedError):
        await agent.run(
            completion_runner,
            Model(litellm_id="openai/gpt-4o"),
            [message("user", "hi")],
        )

    assert costs(by_model(completion_runner)) == {"gpt-4o": 0.25}


async def test_a_reply_that_cannot_be_read_keeps_its_cost_in_the_failed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion_runner = CompletionRunner()
    fake_litellm(monkeypatch, litellm_response(None, response_cost=0.25))
    agent = make_langgraph_agent()

    with pytest.raises(AgentFailedError, match="no text"):
        await agent.run(
            completion_runner,
            Model(litellm_id="openai/gpt-4o"),
            [message("user", "hi")],
        )

    assert costs(by_model(completion_runner)) == {"gpt-4o": 0.25}


@pytest.mark.parametrize(
    ("entrypoint", "problem"),
    [
        ("sample_graphs:build_without_parameters", r"Invalid 'entrypoint': .* cannot be called"),
        ("builtins:max", r"Invalid 'entrypoint': .* cannot be called"),
        (
            "sample_graphs:build_with_two_required_options",
            r"Invalid 'entrypoint': .* cannot be called",
        ),
    ],
)
def test_check_setup_rejects_a_graph_factory_that_cannot_take_the_chat_model(
    entrypoint: str, problem: str
) -> None:
    with pytest.raises(ConfigError, match=problem):
        make_langgraph_agent(entrypoint).check_setup()


@pytest.mark.parametrize(
    "entrypoint",
    [
        "sample_graphs:build_single",
        "sample_graphs:build_with_tools",
        "sample_graphs:build_with_an_option",
        "sample_graphs:build_with_tools_after_an_option",
    ],
)
def test_check_setup_accepts_a_graph_factory_with_the_chat_model_and_optional_tools(
    entrypoint: str,
) -> None:
    make_langgraph_agent(entrypoint).check_setup()


async def test_an_entrypoint_can_be_given_as_a_function() -> None:
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "Hello"})
    agent = make_langgraph_agent(sample_graphs.build_single)

    agent.check_setup()
    messages = await agent.run(CompletionRunner(), model, [message("user", "hi")])

    assert messages[-1].text == "Hello"
