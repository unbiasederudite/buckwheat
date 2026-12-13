"""An Agent's limit on the model calls of one Turn, counted by the CompletionRunner."""

from collections.abc import Callable
from pathlib import Path

import litellm
import pytest

from buckwheat.agents.base import Agent
from buckwheat.exceptions import ModelFailedError, TurnFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from e2e_support import SINGLE, open_session, tool_agent
from fakes import SUMMARY_INSTRUCTIONS, by_model, fake_litellm, litellm_response
from scripted_provider import ScriptedProvider, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]
ADD_2_3 = ("call_1", "add", '{"a": 2, "b": 3}')
HI = [Message(role="user", parts=[TextPart(text="hi")])]
MODEL = Model(litellm_id="openai/gpt-4o")


@pytest.mark.parametrize("method", ["complete", "acomplete"])
async def test_a_call_over_the_limit_is_refused_before_it_is_sent_and_the_earlier_spend_stays(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("one"))
    runner = CompletionRunner().with_model_call_budget(1)

    async def call() -> Message:
        if method == "complete":
            return runner.run(CompletionRequest(MODEL, "Be brief.", HI)).message
        return (await runner.arun(CompletionRequest(MODEL, "Be brief.", HI))).message

    await call()
    with pytest.raises(
        ModelFailedError, match=r"^Cannot call model: 1 calls made, the limit is 1$"
    ):
        await call()

    assert len(requests) == 1
    assert len(runner.model_calls) == 1  # the one call that was made is on the record


async def test_a_runner_without_a_budget_allows_any_number_of_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("again"))
    runner = CompletionRunner()

    for _ in range(5):
        await runner.arun(CompletionRequest(MODEL, "Be brief.", HI))

    assert len(requests) == 5


async def test_the_budget_counts_the_calls_of_every_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_litellm(monkeypatch, litellm_response("one"))
    runner = CompletionRunner().with_model_call_budget(2)
    other = Model(litellm_id="openai/gpt-4o-mini")

    await runner.arun(CompletionRequest(MODEL, "Be brief.", HI))
    await runner.arun(CompletionRequest(other, "Be brief.", HI))

    with pytest.raises(ModelFailedError, match="2 calls made"):
        await runner.arun(CompletionRequest(other, "Be brief.", HI))


async def test_a_call_that_failed_does_not_use_up_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def down(**_: object) -> object:
        raise RuntimeError("down")

    monkeypatch.setattr(litellm, "acompletion", down)
    runner = CompletionRunner().with_model_call_budget(1)

    with pytest.raises(RuntimeError, match="down"):
        await runner.arun(CompletionRequest(MODEL, "Be brief.", HI))
    with pytest.raises(RuntimeError, match="down"):
        await runner.arun(CompletionRequest(MODEL, "Be brief.", HI))


def test_the_limit_of_an_agent_must_be_above_zero() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        Agent.registry.build({**tool_agent(["add"]), "max_model_calls": 0})


async def test_a_tool_loop_stops_when_the_next_model_call_would_pass_the_limit(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."))
    agents = {"assistant": {**tool_agent(["add"]), "max_model_calls": 1}}
    session = await open_session(tmp_path, provider, agents=agents)

    with pytest.raises(TurnFailedError, match="Cannot call model: 1 calls made, the limit is 1"):
        await session.run_turn("Add 2 and 3")

    [failed] = (await session._stored_session.get_conversation()).turns
    assert len(provider.requests) == 1
    assert failed.response_messages == []
    assert sum(s.input_tokens for s in by_model(failed).values()) == 7


async def test_a_loop_within_the_limit_finishes(tmp_path: Path, scripted: Scripted) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."))
    agents = {"assistant": {**tool_agent(["add"]), "max_model_calls": 2}}
    session = await open_session(tmp_path, provider, agents=agents)

    turn = await session.run_turn("Add 2 and 3")

    assert turn.response_messages[-1].text == "The sum is 5."


def summarizing_session_parts(max_model_calls: int) -> tuple[dict[str, object], dict[str, object]]:
    compactor = {
        "type": "summarize",
        "model": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.8,
        "keep_recent_turns": 1,
    }
    plain = {
        "type": "langgraph",
        "instructions": "Answer briefly.",
        "model": "small",
        "entrypoint": SINGLE,
        "max_model_calls": max_model_calls,
    }
    return compactor, plain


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
    compactor, plain = summarizing_session_parts(max_model_calls=1)
    session = await open_session(
        tmp_path,
        provider,
        "plain",
        agents={"plain": plain},
        compactor=compactor,
        context_window=60,
    )
    await session.run_turn(f"first {words}")
    await session.run_turn(f"second {words}")

    turn = await session.run_turn(f"third {words}")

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
    compactor = {
        "type": "summarize",
        "model": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.8,
        "keep_recent_turns": 1,
    }
    agents = {"assistant": {**tool_agent(["add"]), "max_model_calls": 2}}
    session = await open_session(
        tmp_path, provider, agents=agents, compactor=compactor, context_window=60
    )
    await session.run_turn(f"first {words}")
    await session.run_turn(f"second {words}")

    turn = await session.run_turn(f"Add 2 and 3 {words}")

    assert turn.response_messages[-1].text == "The sum is 5."
    assert len(provider.requests) == 5


def runaway_agent(**fields: object) -> dict[str, object]:
    return {
        "type": "langgraph",
        "instructions": "Answer briefly.",
        "model": "small",
        "entrypoint": "sample_graphs:build_runaway",
        **fields,
    }


async def test_the_model_call_limit_stops_a_graph_that_never_ends(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(*[text_reply("again")] * 60)
    agents = {"runaway": runaway_agent(max_model_calls=3)}
    session = await open_session(tmp_path, provider, "runaway", agents=agents)

    with pytest.raises(TurnFailedError, match="Cannot call model: 3 calls made, the limit is 3"):
        await session.run_turn("Go")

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
            "model": "small",
            "entrypoint": "sample_graphs:build_parallel_sync",
            "max_model_calls": 1,
        }
    }
    session = await open_session(tmp_path, provider, agents=agents)

    turn = await session.run_turn("Go")

    assert len(provider.requests) == 2  # both started before either was recorded
    assert turn.response_messages


async def test_a_runner_with_a_budget_counts_only_the_calls_made_after_it_and_keeps_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("one"))
    runner = CompletionRunner()
    await runner.arun(CompletionRequest(MODEL, "Summarize.", HI))

    limited = runner.with_model_call_budget(1)
    await limited.arun(CompletionRequest(MODEL, "Be brief.", HI))
    with pytest.raises(ModelFailedError, match="1 calls made"):
        await limited.arun(CompletionRequest(MODEL, "Be brief.", HI))
    await runner.arun(CompletionRequest(MODEL, "No limit.", HI))

    assert len(requests) == 3
    assert len(runner.model_calls) == 3  # the first, the limited one and the last
    assert requests[1]["model"] == "openai/gpt-4o"
