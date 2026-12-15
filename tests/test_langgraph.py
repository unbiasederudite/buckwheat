"""A LangGraphAgent runs the graph its function builds, through its chat model."""

import asyncio
import functools
from collections.abc import Callable
from typing import Any

import pytest
from litellm.exceptions import AuthenticationError
from pydantic import ValidationError

import sample_graphs
from buckwheat.agents.langchain_adapter.langchain_model import LangChainModel
from buckwheat.agents.langchain_adapter.langchain_tool import LangChainTool
from buckwheat.exceptions import AgentFailedError, ModelFailedError, TurnFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRunner, Model
from fakes import (
    SMALL,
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


async def test_response_messages_and_spend_come_from_the_graph_the_function_builds() -> None:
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
    assert first[0]["content"] == "Be brief.\n\nThink step by step and write down your reasoning."
    assert second[0]["content"] == (
        "Be brief.\n\nUse the reasoning above and give only the final answer."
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


def test_a_function_that_is_not_callable_is_rejected() -> None:
    with pytest.raises(ValidationError, match=r"function\s+Input should be callable"):
        make_langgraph_agent(sample_graphs.NOT_CALLABLE)  # type: ignore[arg-type]


async def test_a_function_that_raises_while_building_the_graph_fails_the_run() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_raises)

    with pytest.raises(AgentFailedError) as raised:
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])

    # the text of a script is not public, but the cause keeps it for the developer
    assert str(raised.value) == "Cannot build graph"
    assert str(raised.value.__cause__) == "script bug"


async def test_an_error_of_the_package_from_the_function_is_not_wrapped() -> None:
    agent = make_langgraph_agent(sample_graphs.build_raises_a_package_error)

    with pytest.raises(ModelFailedError, match=r"^own error$"):
        await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])


async def test_an_error_of_the_package_raised_while_the_graph_runs_is_not_wrapped() -> None:
    agent = make_langgraph_agent(sample_graphs.build_node_raises_a_package_error)

    with pytest.raises(ModelFailedError, match=r"^own error"):
        await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])


async def test_a_function_that_does_not_return_a_compiled_graph_fails_the_turn() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_not_a_graph)

    with pytest.raises(AgentFailedError, match=r"Cannot build graph: it returned int, not a"):
        await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])


async def test_a_function_that_forgets_to_compile_the_graph_is_told_to() -> None:
    agent = make_langgraph_agent(sample_graphs.build_not_compiled)

    with pytest.raises(
        AgentFailedError, match=r"it returned StateGraph, not a .*; call its compile"
    ):
        await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])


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
    "function",
    [sample_graphs.build_without_parameters, max, sample_graphs.build_with_two_required_options],
)
def test_a_function_that_cannot_take_the_chat_model_is_rejected_at_creation(
    function: Callable[..., Any],
) -> None:
    with pytest.raises(ValidationError, match=r"Invalid 'function': .* cannot be called"):
        make_langgraph_agent(function)


def test_a_function_without_a_name_is_shown_by_its_type_when_it_cannot_be_called() -> None:
    function = functools.partial(sample_graphs.build_without_parameters, token="sk-NOT-TO-BE-SHOWN")  # type: ignore[call-arg]  # noqa: S106

    with pytest.raises(ValidationError) as raised:
        make_langgraph_agent(function)

    assert "Invalid 'function': 'functools.partial' cannot be called" in str(raised.value)
    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


def test_the_chat_model_and_the_tool_of_the_package_can_be_imported_from_both_agent_modules() -> (
    None
):
    from buckwheat.agents import langchain, langgraph

    assert langgraph.LangChainModel is langchain.LangChainModel is LangChainModel
    assert langgraph.LangChainTool is langchain.LangChainTool is LangChainTool


async def test_a_chat_model_made_at_module_level_is_counted_with_the_chat_model_of_the_turn() -> (
    None
):
    completion_runner = CompletionRunner()
    turn_model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "improved"})
    agent = make_langgraph_agent(sample_graphs.build_fixed_then_turn_model)

    response_messages = await agent.run(completion_runner, turn_model, [message("user", "hi")])

    assert [reply.text for reply in response_messages] == ["fixed", "improved"]
    assert [call.model_id for call in completion_runner.model_calls] == ["gpt-4o-mini", "gpt-4o"]
    assert [call.message_id for call in completion_runner.model_calls] == [
        reply.id for reply in response_messages
    ]


async def test_the_limit_of_model_calls_counts_a_chat_model_made_at_module_level() -> None:
    completion_runner = CompletionRunner().with_model_call_budget(1)
    agent = make_langgraph_agent(sample_graphs.build_fixed_then_turn_model)

    with pytest.raises(ModelFailedError, match=r"1 calls made, the limit is 1"):
        await agent.run(completion_runner, SMALL, [message("user", "hi")])


async def test_two_turns_that_share_a_chat_model_count_their_own_calls() -> None:
    agent = make_langgraph_agent(sample_graphs.build_static_graph)
    runners = [CompletionRunner(), CompletionRunner()]

    await asyncio.gather(
        *(agent.run(runner, SMALL, [message("user", "hi")]) for runner in runners),
        agent.run(runners[0], SMALL, [message("user", "again")]),
    )

    assert [len(runner.model_calls) for runner in runners] == [2, 1]


async def test_a_graph_built_once_at_module_level_runs_with_the_fixed_models_only() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_static_graph)

    response_messages = await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])

    assert [reply.text for reply in response_messages] == ["fixed"]
    assert [call.model_id for call in completion_runner.model_calls] == ["gpt-4o-mini"]


async def test_a_call_in_asyncio_to_thread_is_part_of_the_turn() -> None:
    completion_runner = CompletionRunner()
    agent = make_langgraph_agent(sample_graphs.build_calls_from_to_thread)

    await agent.run(completion_runner, UNUSED_MODEL, [message("user", "hi")])

    assert len(completion_runner.model_calls) == 1


async def test_a_call_in_a_thread_the_graph_starts_itself_fails_with_a_clear_error() -> None:
    agent = make_langgraph_agent(sample_graphs.build_calls_from_its_own_thread)

    with pytest.raises(AgentFailedError, match=r"^Cannot call chat model: no Turn is running"):
        await agent.run(CompletionRunner(), UNUSED_MODEL, [message("user", "hi")])
