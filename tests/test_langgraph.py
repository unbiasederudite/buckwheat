import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from litellm.exceptions import AuthenticationError
from litellm.types.utils import PromptTokensDetailsWrapper
from litellm.types.utils import Usage as LiteLLMUsage
from pydantic import ValidationError

from agent.agents.langgraph import LangGraphAgent, ModelChat
from agent.exceptions import AgentFailedError, ConfigError, TurnFailedError
from agent.messages import Message, TextPart
from agent.model import Model
from agent.usage import Usage
from fakes import fake_litellm, litellm_reply, make_manager

UNUSED_MODEL = Model(litellm_model_id="x/y")
SINGLE = "sample_graphs:build_single"
TWO_STEPS = "sample_graphs:build_two_steps"


def make_langgraph_agent(entrypoint: str = SINGLE, **fields: Any) -> LangGraphAgent:
    return LangGraphAgent(
        instructions="Be brief.", model_name="small", entrypoint=entrypoint, **fields
    )


def message(role: str, text: str) -> Message:
    return Message(role=role, parts=[TextPart(text=text)])  # type: ignore[arg-type]


async def test_response_messages_and_usage_come_from_the_graph_the_entrypoint_builds() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "Hello there"})

    result = await make_langgraph_agent().run(model, [message("user", "hi")])

    assert result.response_messages == [message("assistant", "Hello there")]
    assert result.usage == Usage(input_tokens=10, output_tokens=20)


async def test_request_carries_instructions_then_the_whole_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch)
    model = Model(litellm_model_id="openai/gpt-4o")
    history = [message("user", "hi"), message("assistant", "hello"), message("user", "again")]

    await make_langgraph_agent().run(model, history)

    assert [request["messages"] for request in requests] == [
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ]
    ]


async def test_cache_input_tokens_survive_the_trip_through_the_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    details = PromptTokensDetailsWrapper(cached_tokens=10, cache_creation_tokens=30)
    usage = LiteLLMUsage(
        prompt_tokens=100, completion_tokens=20, total_tokens=120, prompt_tokens_details=details
    )
    fake_litellm(monkeypatch, litellm_reply(usage=usage))
    model = Model(litellm_model_id="openai/gpt-4o")

    result = await make_langgraph_agent().run(model, [message("user", "hi")])

    assert result.usage == Usage(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=10,
        cache_write_input_tokens=30,
    )


async def test_a_graph_with_two_model_calls_replies_with_the_last_and_counts_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(
        monkeypatch,
        litellm_reply("add 2 and 2", prompt_tokens=7, completion_tokens=1),
        litellm_reply("4", prompt_tokens=11, completion_tokens=1),
    )
    agent = make_langgraph_agent(TWO_STEPS)
    model = Model(litellm_model_id="openai/gpt-4o")

    result = await agent.run(model, [message("user", "what is 2 + 2?")])

    first, second = (request["messages"] for request in requests)
    assert result.response_messages == [message("assistant", "4")]
    assert result.usage == Usage(input_tokens=18, output_tokens=2)
    assert first[0]["content"] == "Be brief. Think step by step and write down your reasoning."
    assert second[0]["content"] == (
        "Be brief. Use the reasoning above and give only the final answer."
    )
    assert second[1:] == [
        {"role": "user", "content": "what is 2 + 2?"},
        {"role": "assistant", "content": "add 2 and 2"},
    ]


def test_a_langgraph_agent_without_an_entrypoint_is_rejected() -> None:
    with pytest.raises(ValidationError, match=r"entrypoint\s+Field required"):
        LangGraphAgent(instructions="Be brief.", model_name="small")  # type: ignore[call-arg]


def test_check_setup_rejects_an_entrypoint_that_cannot_be_loaded_naming_it() -> None:
    with pytest.raises(ConfigError, match=r"Cannot load 'sample_graphs:nowhere'"):
        make_langgraph_agent("sample_graphs:nowhere").check_setup()


def test_check_setup_rejects_an_entrypoint_that_is_not_callable() -> None:
    with pytest.raises(ConfigError, match=r"Invalid 'entrypoint'.*not callable"):
        make_langgraph_agent("sample_graphs:NOT_CALLABLE").check_setup()


def test_check_setup_accepts_a_loadable_entrypoint() -> None:
    make_langgraph_agent().check_setup()


async def test_an_entrypoint_that_raises_while_building_the_graph_fails_the_run() -> None:
    agent = make_langgraph_agent("sample_graphs:build_raises")

    with pytest.raises(AgentFailedError, match=r"Cannot run graph: ValueError: script bug"):
        await agent.run(UNUSED_MODEL, [message("user", "hi")])


async def test_an_entrypoint_that_does_not_return_a_compiled_graph_fails_the_turn() -> None:
    agent = make_langgraph_agent("sample_graphs:build_not_a_graph")

    with pytest.raises(AgentFailedError, match=r"Cannot run entrypoint: it returned int, not a"):
        await agent.run(UNUSED_MODEL, [message("user", "hi")])


async def test_the_reply_is_found_even_when_the_graph_removes_input_messages() -> None:
    history = [message("user", "one"), message("assistant", "two"), message("user", "three")]

    agent = make_langgraph_agent("sample_graphs:build_trimming")

    result = await agent.run(UNUSED_MODEL, history)

    assert result.response_messages == [message("assistant", "the reply")]


async def test_a_reply_whose_id_looks_like_an_input_id_is_still_found() -> None:
    agent = make_langgraph_agent("sample_graphs:build_reply_with_a_guessable_id")

    result = await agent.run(UNUSED_MODEL, [message("user", "hi")])

    assert result.response_messages == [message("assistant", "the reply")]


async def test_a_graph_whose_output_has_no_messages_list_fails_the_turn() -> None:
    agent = make_langgraph_agent("sample_graphs:build_without_messages")

    with pytest.raises(AgentFailedError, match="Cannot run graph: its output has no 'messages'"):
        await agent.run(UNUSED_MODEL, [message("user", "hi")])


def test_the_chat_model_rejects_unknown_fields_without_echoing_their_values() -> None:
    with pytest.raises(ValidationError, match="typo") as raised:
        ModelChat(model=UNUSED_MODEL, instructions="Be brief.", typo="sk-NOT-TO-BE-SHOWN")  # type: ignore[call-arg]

    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


def test_the_chat_model_can_be_called_synchronously_and_totals_its_tokens() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "hi there"})
    chat = ModelChat(model=model, instructions="Be brief.")

    reply = chat.invoke("hi")

    assert reply.content == "hi there"
    assert chat.usage == Usage(input_tokens=10, output_tokens=20)


def test_a_synchronous_call_without_text_keeps_the_tokens_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(monkeypatch, litellm_reply(None))
    chat = ModelChat(model=Model(litellm_model_id="openai/gpt-4o"), instructions="Be brief.")

    with pytest.raises(AgentFailedError, match="no text"):
        chat.invoke("hi")

    assert chat.usage == Usage(input_tokens=7, output_tokens=3)


def test_parallel_synchronous_calls_do_not_lose_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    add = Usage.__add__

    def slow_add(self: Usage, other: Usage) -> Usage:
        time.sleep(0.001)  # widens the gap between reading the total and writing it back
        return add(self, other)

    monkeypatch.setattr(Usage, "__add__", slow_add)
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    chat = ModelChat(model=model, instructions="Be brief.")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: chat.invoke("hi"), range(32)))

    assert chat.usage == Usage(input_tokens=320, output_tokens=640)


async def test_stop_sequences_reach_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = fake_litellm(monkeypatch)
    chat = ModelChat(model=Model(litellm_model_id="openai/gpt-4o"), instructions="Be brief.")

    await chat.ainvoke("hi", stop=["END"])
    chat.invoke("hi", stop=["END"])
    await chat.ainvoke("hi")

    assert [request.get("stop") for request in requests] == [["END"], ["END"], None]


async def test_a_per_call_argument_the_chat_model_cannot_apply_is_rejected() -> None:
    chat = ModelChat(model=Model(litellm_model_id="openai/gpt-4o"), instructions="Be brief.")
    expected = r"Cannot call the chat model with temperature: set model parameters in the Agent's"

    with pytest.raises(ValueError, match=expected):
        await chat.ainvoke("hi", temperature=0.3)
    with pytest.raises(ValueError, match=expected):
        chat.invoke("hi", temperature=0.3)


async def test_a_node_written_the_common_sync_way_gets_its_reply_and_tokens() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "sync ok"})
    agent = make_langgraph_agent("sample_graphs:build_single_sync")

    result = await agent.run(model, [message("user", "hi")])

    assert result.response_messages == [message("assistant", "sync ok")]
    assert result.usage == Usage(input_tokens=10, output_tokens=20)


async def test_a_node_that_fails_after_a_model_call_keeps_the_tokens_it_spent() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent("sample_graphs:build_fails_after_a_call")

    with pytest.raises(
        AgentFailedError, match=r"Cannot run graph: RuntimeError: node broke"
    ) as raised:
        await agent.run(model, [message("user", "hi")])

    assert raised.value.usage == Usage(input_tokens=10, output_tokens=20)


async def test_a_failed_turn_is_stored_with_the_tokens_spent_before_the_failure() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent("sample_graphs:build_fails_after_a_call")
    manager = make_manager(agent, models={"small": model})
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError):
        await session.send_turn("hi")

    assert await session.usage() == Usage(input_tokens=10, output_tokens=20)


async def test_a_graph_that_calls_the_model_but_adds_no_message_still_reports_its_tokens() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    agent = make_langgraph_agent("sample_graphs:build_calls_but_adds_nothing")

    with pytest.raises(AgentFailedError, match="it added no AI message") as raised:
        await agent.run(model, [message("user", "hi")])

    assert raised.value.usage == Usage(input_tokens=10, output_tokens=20)


async def test_a_reply_without_text_fails_the_turn_with_its_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(monkeypatch, litellm_reply(None))
    model = Model(litellm_model_id="openai/gpt-4o")

    with pytest.raises(AgentFailedError, match="Cannot run graph: Cannot read reply") as raised:
        await make_langgraph_agent().run(model, [message("user", "hi")])

    assert raised.value.usage == Usage(input_tokens=7, output_tokens=3)


async def test_a_graph_that_adds_nothing_fails_even_when_the_history_has_an_ai_message() -> None:
    agent = make_langgraph_agent("sample_graphs:build_silent")
    history = [message("user", "hi"), message("assistant", "hello"), message("user", "again")]

    with pytest.raises(AgentFailedError, match="Cannot run graph: it added no AI message"):
        await agent.run(UNUSED_MODEL, history)


def test_the_chat_model_reply_carries_its_tokens_for_langchain() -> None:
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})

    reply = ModelChat(model=model, instructions="Be brief.").invoke("hi")

    assert reply.usage_metadata == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "input_token_details": {"cache_read": 0, "cache_creation": 0},
    }


async def test_a_graph_that_adds_no_message_fails_the_turn() -> None:
    agent = make_langgraph_agent("sample_graphs:build_silent")

    with pytest.raises(AgentFailedError, match="Cannot run graph: it added no AI message"):
        await agent.run(UNUSED_MODEL, [message("user", "hi")])


async def test_the_agents_model_params_reach_the_request_over_the_models_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch)
    model = Model(
        litellm_model_id="openai/gpt-4o", litellm_params={"temperature": 1.0, "timeout": 30}
    )
    agent = make_langgraph_agent(model_params={"temperature": 0.1})
    manager = make_manager(agent, models={"small": model})
    session = await manager.create_session("helper")

    await session.send_turn("hi")

    assert [(r["model"], r["temperature"], r["timeout"]) for r in requests] == [
        ("openai/gpt-4o", 0.1, 30)
    ]


async def test_a_param_the_model_does_not_support_fails_the_turn_instead_of_being_dropped() -> None:
    model = Model(
        litellm_model_id="openai/o3-mini", litellm_params={"api_base": "http://127.0.0.1:9"}
    )
    agent = make_langgraph_agent(model_params={"temperature": 0.1})
    manager = make_manager(agent, models={"small": model})
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError, match=r"UnsupportedParamsError.*temperature"):
        await session.send_turn("hi")

    assert await session.history() == []


async def test_provider_error_fails_the_turn_and_leaves_history_unchanged() -> None:
    refusal = AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o")
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": refusal})
    manager = make_manager(make_langgraph_agent(), models={"small": model})
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError, match=r"AuthenticationError.*bad key"):
        await session.send_turn("hi")

    assert await session.history() == []
