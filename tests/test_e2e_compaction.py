"""End to end: long conversations are compacted through the real LiteLLM, scripted provider."""

from collections.abc import Callable
from pathlib import Path

import pytest

from buckwheat.exceptions import TurnFailedError
from buckwheat.session import Session
from e2e_support import open_session
from fakes import SUMMARY_INSTRUCTIONS
from scripted_provider import ScriptedProvider, error_reply, text_reply

Scripted = Callable[..., ScriptedProvider]
WORDS = " ".join(["word"] * 15)
COMPACTION = {
    "type": "summarize",
    "model_name": "small",
    "instructions": SUMMARY_INSTRUCTIONS,
    "threshold": 0.8,
    "keep_recent_turns": 1,
}


async def open_compacting_session(tmp_path: Path, provider: ScriptedProvider) -> Session:
    return await open_session(tmp_path, provider, "plain", compaction=COMPACTION, context_window=60)


async def test_the_third_turn_summarizes_the_first_through_a_separate_model_call(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("answer 1"),
        text_reply("answer 2", prompt_tokens=50),
        text_reply("They counted words.", prompt_tokens=100, completion_tokens=10),
        text_reply("answer 3", prompt_tokens=7, completion_tokens=3),
    )
    session = await open_compacting_session(tmp_path, provider)

    await session.send_turn(f"first {WORDS}")
    await session.send_turn(f"second {WORDS}")
    before = await session.usage()
    turn = await session.send_turn(f"third {WORDS}")

    summarizer, agent = provider.requests[2:]
    assert [m["role"] for m in summarizer["messages"]] == ["system", "user"]
    assert summarizer["messages"][0]["content"] == SUMMARY_INSTRUCTIONS
    assert summarizer["messages"][1]["content"] == (
        f"<conversation>\nuser: first {WORDS}\nassistant: answer 1\n</conversation>\n\n"
        "Write the summary of the conversation above."
    )
    assert "tools" not in summarizer
    assert [(m["role"], m["content"]) for m in agent["messages"]][1:] == [
        # the summary and the next question reach the provider as one user message
        (
            "user",
            "<conversation_summary>\nThey counted words.\n</conversation_summary>"
            f"\n\nsecond {WORDS}",
        ),
        ("assistant", "answer 2"),
        ("user", f"third {WORDS}"),
    ]
    assert turn.response_messages[0].text == "answer 3"
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (107, 13)
    assert await session.usage() == before + turn.usage  # the summarized Turn's spend is kept


async def test_the_summarizer_gets_the_params_of_the_compaction_and_the_agent_does_not(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("answer 1"),
        text_reply("answer 2", prompt_tokens=50),
        text_reply("They counted words."),
        text_reply("answer 3"),
    )
    compaction = {**COMPACTION, "model_params": {"temperature": 0.25, "max_tokens": 77}}
    session = await open_session(
        tmp_path, provider, "plain", compaction=compaction, context_window=60
    )

    for text in ("first", "second", "third"):
        await session.send_turn(f"{text} {WORDS}")

    summarizer, agent = provider.requests[2:]
    assert (summarizer["temperature"], summarizer["max_tokens"]) == (0.25, 77)
    assert "temperature" not in agent
    assert "max_tokens" not in agent


async def test_a_later_compaction_summarizes_the_earlier_summary_with_the_turns_after_it(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("answer 1", prompt_tokens=50),
        text_reply("answer 2", prompt_tokens=50),
        text_reply("SUMMARY ONE"),
        text_reply("answer 3", prompt_tokens=50),
        text_reply("SUMMARY TWO"),
        text_reply("answer 4"),
    )
    session = await open_compacting_session(tmp_path, provider)

    for i in range(1, 5):
        await session.send_turn(f"turn {i} {WORDS}")

    second_summarizer = provider.requests[4]["messages"][1]["content"]
    assert second_summarizer == (
        "<conversation>\nuser: <conversation_summary>\nSUMMARY ONE\n</conversation_summary>\n"
        f"user: turn 2 {WORDS}\nassistant: answer 2\n</conversation>\n\n"
        "Write the summary of the conversation above."
    )
    history = [m.text for m in await session.history()]
    assert history == [
        "<conversation_summary>\nSUMMARY TWO\n</conversation_summary>",
        f"turn 3 {WORDS}",
        "answer 3",
        f"turn 4 {WORDS}",
        "answer 4",
    ]
    turns = await session._memory.list_turns(session.session_id)
    [summary, *_] = turns
    assert summary.response_messages == []  # the summary Turn comes first
    assert len(turns) == 3


async def test_a_failing_summary_fails_the_turn_leaves_the_history_alone_and_is_retried_later(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("answer 1"),
        text_reply("answer 2", prompt_tokens=50),
        error_reply(500),
        text_reply("A SUMMARY"),
        text_reply("answer 3"),
    )
    session = await open_compacting_session(tmp_path, provider)
    await session.send_turn(f"first {WORDS}")
    await session.send_turn(f"second {WORDS}")
    before = await session.history()

    with pytest.raises(
        TurnFailedError,
        match=r"^CompactionFailedError: Cannot compact history \(Caused by .*InternalServerError",
    ):
        await session.send_turn(f"third {WORDS}")
    assert await session.history() == before
    turn = await session.send_turn(f"third {WORDS}")

    assert turn.response_messages[0].text == "answer 3"
    assert "A SUMMARY" in (await session.history())[0].text


async def test_a_conversation_that_fits_is_never_summarized(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(*[text_reply(f"answer {i}") for i in range(5)])
    session = await open_session(
        tmp_path, provider, "plain", compaction=COMPACTION, context_window=1_000_000
    )

    for i in range(5):
        await session.send_turn(f"turn {i}")

    assert len(provider.requests) == 5
    assert len(await session.history()) == 10
