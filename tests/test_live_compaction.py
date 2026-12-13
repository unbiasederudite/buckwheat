"""Real calls: compaction with good and bad settings, end to end; opt-in with `make live`."""

from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from buckwheat.message import Message
from e2e_support import SINGLE
from fakes import SUMMARY_INSTRUCTIONS, AgentSession
from live_support import LIVE, example_config, open_config_session, tool_calls

pytestmark = LIVE

FACTS = "My name is Ada, I live in Lviv and my lucky number is 42. Reply with: ok."
RECALL = (
    "Using only what I told you: my name, my city and my lucky number? "
    "Answer in one short sentence that includes all three."
)
TAG = "<conversation_summary>\n"


def summarize(**fields: Any) -> dict[str, Any]:
    return {
        "type": "summarize",
        "model": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "model_params": {"temperature": 0, "max_tokens": 300},
        "threshold": 0.5,
        "keep_recent_turns": 1,
        **fields,
    }


async def session_with(
    tmp_path: Path,
    compactor: dict[str, Any],
    window: int | None = 150,
    tools: bool = False,
    **agent_fields: Any,
) -> AgentSession:
    data = example_config(compactor=compactor)
    if window is not None:
        data["models"]["small"]["context_window"] = window
    if not tools:
        data["agents"]["assistant"]["entrypoint"] = SINGLE
        data["agents"]["assistant"]["tools"] = []
    data["agents"]["assistant"].update(agent_fields)
    return await open_config_session(tmp_path, data)


async def filler(session: AgentSession, words: list[str]) -> list[str]:
    """Send trivial Turns; return the first message of the context after each of them."""
    firsts = []
    for word in words:
        await session.run_turn(f"Reply with the single word: {word}.")
        firsts.append((await session._stored_session.get_conversation()).context[0].text)
    return firsts


async def send_until_it_fails(session: AgentSession) -> tuple[TurnFailedError, list[Message], int]:
    """Send trivial Turns until one fails (the first compaction), give up after 12.

    Returns the error, and the history and the input tokens spent just before the failed Turn.
    """
    for n in range(12):
        before = await session.get_messages()
        spent = (await session.get_spend()).input_tokens
        try:
            await session.run_turn(f"Reply with the single word: w{n}.")
        except TurnFailedError as error:
            return error, before, spent
    pytest.fail("no Turn failed")


def recalled(text: str) -> list[bool]:
    return [word in text for word in ("Ada", "Lviv", "42")]


# --- good settings ---


async def test_three_facts_survive_several_compactions(tmp_path: Path) -> None:
    session = await session_with(tmp_path, summarize())
    await session.run_turn(FACTS)

    firsts = await filler(session, ["one", "two", "three", "four", "five", "six"])
    turn = await session.run_turn(RECALL)

    assert len({f for f in firsts if f.startswith(TAG)}) >= 3  # it was summarized again and again
    assert recalled(turn.response_messages[-1].text) == [True, True, True]


async def test_a_conversation_shorter_than_the_kept_turns_is_never_summarized(
    tmp_path: Path,
) -> None:
    session = await session_with(tmp_path, summarize(keep_recent_turns=20))
    await session.run_turn(FACTS)

    firsts = await filler(session, ["one", "two", "three", "four"])

    assert not any(f.startswith(TAG) for f in firsts)
    assert len(await session.get_messages()) == 10


async def test_a_window_the_chat_never_fills_never_summarizes(tmp_path: Path) -> None:
    session = await session_with(tmp_path, summarize(), window=None)  # the model's own 128000
    await session.run_turn(FACTS)

    firsts = await filler(session, ["one", "two", "three", "four"])

    assert not any(f.startswith(TAG) for f in firsts)


async def test_tool_results_are_remembered_through_a_summary(tmp_path: Path) -> None:
    session = await session_with(tmp_path, summarize(), window=200, tools=True)
    added = await session.run_turn("Use the current_time tool for UTC, then reply with: done.")
    assert "current_time" in [call.tool_name for call in tool_calls(added)]

    firsts = await filler(session, ["one", "two", "three", "four"])
    turn = await session.run_turn("Which tool did you call earlier? Answer with its name only.")

    assert any(f.startswith(TAG) for f in firsts)
    assert "current_time" in turn.response_messages[-1].text


async def test_a_bigger_model_can_write_the_summaries(tmp_path: Path) -> None:
    session = await session_with(tmp_path, summarize(model="large"))
    await session.run_turn(FACTS)

    firsts = await filler(session, ["one", "two", "three", "four"])
    turn = await session.run_turn(RECALL)

    assert any(f.startswith(TAG) for f in firsts)
    assert recalled(turn.response_messages[-1].text) == [True, True, True]
    spend = (await session._stored_session.get_conversation()).spend
    assert any("mini" not in model_id for model_id in spend)  # the summarizer's calls


async def test_the_usage_of_summarized_turns_stays_in_the_session_total(tmp_path: Path) -> None:
    session = await session_with(tmp_path, summarize())
    await session.run_turn(FACTS)
    await filler(session, ["one", "two", "three", "four"])

    conversation = await session._stored_session.get_conversation()
    total = await session.get_spend()

    assert conversation.context[0].text.startswith(TAG)
    assert conversation.compaction is not None
    assert conversation.compaction.spend.input_tokens  # what the summarized Turns used
    assert conversation.spend == total
    assert total.input_tokens > 0
    assert total.cost_usd is not None


# --- settings that are wrong or extreme ---


async def test_a_window_far_too_small_summarizes_all_the_time_and_still_works(
    tmp_path: Path,
) -> None:
    session = await session_with(tmp_path, summarize(), window=10)
    await session.run_turn(FACTS)

    firsts = await filler(session, ["one", "two", "three"])
    turn = await session.run_turn(RECALL)

    assert all(f.startswith(TAG) for f in firsts[1:])
    assert turn.response_messages
    assert (
        len((await session._stored_session.get_conversation()).context) <= 1 + 2 * 2
    )  # the summary, the kept Turn, the new one


async def test_a_threshold_of_one_still_summarizes_once_the_window_is_full(
    tmp_path: Path,
) -> None:
    session = await session_with(tmp_path, summarize(threshold=1.0), window=60)
    await session.run_turn(FACTS)

    firsts = await filler(session, ["one", "two", "three", "four", "five"])

    assert any(f.startswith(TAG) for f in firsts)


async def test_a_summary_cut_off_by_max_tokens_fails_the_turn_and_loses_nothing(
    tmp_path: Path,
) -> None:
    session = await session_with(tmp_path, summarize(model_params={"max_tokens": 5}))
    await session.run_turn(FACTS)

    error, before, spent = await send_until_it_fails(session)

    assert str(error).startswith("CompactorFailedError: Cannot compact conversation (Caused by ")
    assert "cut off by the token limit" in str(error)
    assert await session.get_messages() == before
    assert (await session.get_spend()).input_tokens > spent  # the summary call was billed


async def test_a_summarizer_the_provider_refuses_fails_the_turn_with_a_labelled_error(
    tmp_path: Path,
) -> None:
    session = await session_with(tmp_path, summarize(model_params={"temperature": 9}))
    await session.run_turn(FACTS)

    error, before, _ = await send_until_it_fails(session)

    assert str(error).startswith("CompactorFailedError: Cannot compact conversation (Caused by ")
    assert "BadRequestError" in str(error)
    assert await session.get_messages() == before


async def test_a_model_the_library_does_not_know_fails_fast_without_a_window(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    data = example_config(compactor=summarize())
    data["models"]["small"]["litellm_id"] = "openai/gpt-4o-mini-not-a-real-model"
    data["agents"]["assistant"]["entrypoint"] = SINGLE
    data["agents"]["assistant"]["tools"] = []
    session = await open_config_session(tmp_path, data)

    with pytest.raises(
        TurnFailedError, match=r"Cannot compact conversation \(Caused by ConfigError\)"
    ):
        await session.run_turn("Say hi.")
    assert "Missing 'context_window'" in caplog.text

    assert (await session.get_spend()).input_tokens == 0
