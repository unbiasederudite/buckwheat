"""An Agent's limit on the model calls of one Turn, counted by the Turn's ledger."""

from collections.abc import Callable
from pathlib import Path

import pytest

from buckwheat.agents.base import Agent
from buckwheat.cost import Cost
from buckwheat.exceptions import ModelFailedError, TurnFailedError
from buckwheat.ledger import SpendLedger
from buckwheat.messages import Message, TextPart
from buckwheat.model import Model
from buckwheat.spend import Spend
from buckwheat.usage import Usage
from e2e_support import SINGLE, open_session, tool_agent
from fakes import SUMMARY_INSTRUCTIONS, fake_litellm, litellm_reply
from scripted_provider import ScriptedProvider, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]
ADD_2_3 = ("call_1", "add", '{"a": 2, "b": 3}')
HI = [Message(role="user", parts=[TextPart(text="hi")])]


def spend_of_one_call() -> Spend:
    return Spend(usage=Usage(input_tokens=1, output_tokens=1), cost=Cost())


def test_a_ledger_has_no_limit_until_it_is_given_one() -> None:
    ledger = SpendLedger()

    assert (ledger.max_calls, ledger.calls_left) == (None, None)

    ledger.record("m", spend_of_one_call())

    assert ledger.calls_left is None


def test_a_limit_counts_the_calls_made_after_it_is_given() -> None:
    ledger = SpendLedger()
    ledger.record("summary", spend_of_one_call())

    ledger.limit_calls(2)
    assert (ledger.max_calls, ledger.calls_left) == (2, 2)

    ledger.record("m", spend_of_one_call())
    assert ledger.calls_left == 1
    ledger.record("m", spend_of_one_call())
    assert ledger.calls_left == 0

    ledger.limit_calls(None)
    assert ledger.calls_left is None


@pytest.mark.parametrize("method", ["complete", "acomplete"])
async def test_a_call_over_the_limit_is_refused_before_it_is_sent_and_the_earlier_spend_stays(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    requests = fake_litellm(monkeypatch, litellm_reply("one"))
    ledger = SpendLedger()
    ledger.limit_calls(1)
    model = Model(litellm_model_id="openai/gpt-4o")

    async def call() -> Message:
        if method == "complete":
            return model.complete("Be brief.", HI, spend_ledger=ledger)
        return await model.acomplete("Be brief.", HI, spend_ledger=ledger)

    await call()
    with pytest.raises(
        ModelFailedError, match=r"^Cannot call model: 1 calls made in this Turn, the limit is 1$"
    ):
        await call()

    assert len(requests) == 1
    assert ledger.calls_left == 0  # the one call that was made is on the ledger


async def test_a_ledger_without_a_limit_allows_any_number_of_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_reply("again"))
    ledger = SpendLedger()
    model = Model(litellm_model_id="openai/gpt-4o")

    for _ in range(5):
        await model.acomplete("Be brief.", HI, spend_ledger=ledger)

    assert len(requests) == 5


def test_the_limit_of_an_agent_must_be_above_zero() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        Agent.build_plugin({**tool_agent(["add"]), "max_model_calls": 0})


async def test_a_tool_loop_stops_when_the_next_model_call_would_pass_the_limit(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."))
    agents = {"assistant": {**tool_agent(["add"]), "max_model_calls": 1}}
    session = await open_session(tmp_path, provider, agents=agents)

    with pytest.raises(
        TurnFailedError, match="Cannot call model: 1 calls made in this Turn, the limit is 1"
    ):
        await session.send_turn("Add 2 and 3")

    [failed] = await session._memory.list_turns(session.session_id)
    assert len(provider.requests) == 1
    assert failed.response_messages == []
    assert sum(s.usage.input_tokens for s in failed.spend.values()) == 7


async def test_a_loop_within_the_limit_finishes(tmp_path: Path, scripted: Scripted) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."))
    agents = {"assistant": {**tool_agent(["add"]), "max_model_calls": 2}}
    session = await open_session(tmp_path, provider, agents=agents)

    turn = await session.send_turn("Add 2 and 3")

    assert turn.response_messages[-1].text == "The sum is 5."


def summarizing_session_parts(max_model_calls: int) -> tuple[dict[str, object], dict[str, object]]:
    compaction = {
        "type": "summarize",
        "model_name": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.8,
        "keep_recent_turns": 1,
    }
    plain = {
        "type": "langgraph",
        "instructions": "Answer briefly.",
        "model_name": "small",
        "entrypoint": SINGLE,
        "max_model_calls": max_model_calls,
    }
    return compaction, plain


async def test_the_summarizers_call_does_not_use_up_the_agents_calls(
    tmp_path: Path, scripted: Scripted
) -> None:
    words = " ".join(["word"] * 15)
    provider = scripted(
        text_reply("answer 1"),
        text_reply("answer 2", prompt_tokens=50),
        text_reply("They counted words."),
        text_reply("answer 3"),
    )
    compaction, plain = summarizing_session_parts(max_model_calls=1)
    session = await open_session(
        tmp_path,
        provider,
        "plain",
        agents={"plain": plain},
        compaction=compaction,
        context_window=60,
    )
    await session.send_turn(f"first {words}")
    await session.send_turn(f"second {words}")

    turn = await session.send_turn(f"third {words}")

    assert turn.response_messages[-1].text == "answer 3"
    assert len(provider.requests) == 4  # the summary, and the one call the Agent may make


async def test_a_tool_loop_that_fits_its_limit_is_not_cut_short_by_a_summary(
    tmp_path: Path, scripted: Scripted
) -> None:
    words = " ".join(["word"] * 15)
    provider = scripted(
        text_reply("answer 1"),
        text_reply("answer 2", prompt_tokens=50),
        text_reply("They counted words."),
        tool_reply(ADD_2_3),
        text_reply("The sum is 5."),
    )
    compaction = {
        "type": "summarize",
        "model_name": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.8,
        "keep_recent_turns": 1,
    }
    agents = {"assistant": {**tool_agent(["add"]), "max_model_calls": 2}}
    session = await open_session(
        tmp_path, provider, agents=agents, compaction=compaction, context_window=60
    )
    await session.send_turn(f"first {words}")
    await session.send_turn(f"second {words}")

    turn = await session.send_turn(f"Add 2 and 3 {words}")

    assert turn.response_messages[-1].text == "The sum is 5."
    assert len(provider.requests) == 5


def runaway_agent(**fields: object) -> dict[str, object]:
    return {
        "type": "langgraph",
        "instructions": "Answer briefly.",
        "model_name": "small",
        "entrypoint": "sample_graphs:build_runaway",
        **fields,
    }


async def test_the_model_call_limit_stops_a_graph_that_never_ends(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(*[text_reply("again")] * 60)
    agents = {"runaway": runaway_agent(max_model_calls=3)}
    session = await open_session(tmp_path, provider, "runaway", agents=agents)

    with pytest.raises(
        TurnFailedError, match="Cannot call model: 3 calls made in this Turn, the limit is 3"
    ):
        await session.send_turn("Go")

    assert len(provider.requests) == 3


async def test_parallel_nodes_that_call_at_the_same_moment_can_pass_the_limit_by_their_number(
    tmp_path: Path, scripted: Scripted
) -> None:
    """Documented limit: calls are counted when they finish, so two that start together both run."""
    provider = scripted(text_reply("one", delay=0.3), text_reply("two", delay=0.3), text_reply("x"))
    agents = {
        "assistant": {
            "type": "langgraph",
            "instructions": "Answer briefly.",
            "model_name": "small",
            "entrypoint": "sample_graphs:build_parallel_sync",
            "max_model_calls": 1,
        }
    }
    session = await open_session(tmp_path, provider, agents=agents)

    turn = await session.send_turn("Go")

    assert len(provider.requests) == 2  # both started before either was recorded
    assert turn.error_message is None
