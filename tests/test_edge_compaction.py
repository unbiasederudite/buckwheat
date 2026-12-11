"""Edge cases of compaction, through the whole stack and a scripted provider."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from buckwheat.bootstrap import build_harness
from buckwheat.config import Config
from e2e_support import TOOL_LOOP, load_from_file, make_config, tool_agent
from fakes import SUMMARY_INSTRUCTIONS, AgentSession, start_session
from scripted_provider import ScriptedProvider, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]
COMPACTOR = {
    "type": "summarize",
    "model": "small",
    "instructions": SUMMARY_INSTRUCTIONS,
    "threshold": 0.8,
    "keep_recent_turns": 1,
}


def summarizer_requests(provider: ScriptedProvider) -> list[dict[str, Any]]:
    return [r for r in provider.requests if r["messages"][0]["content"] == SUMMARY_INSTRUCTIONS]


async def session_with_windows(
    tmp_path: Path, provider: ScriptedProvider, small: int, large: int, **config: object
) -> tuple[AgentSession, Config]:
    full = make_config(
        provider,
        agents={"assistant": tool_agent(["repeat", "sleep_async"], TOOL_LOOP)},
        compactor=COMPACTOR,
        **config,  # type: ignore[arg-type]
    )
    full["models"]["small"]["context_window"] = small
    full["models"]["large"]["context_window"] = large
    loaded = load_from_file(tmp_path, full)
    session = await start_session(build_harness(loaded), loaded.agents["assistant"])
    return session, loaded


async def test_the_window_of_the_model_the_turn_asks_for_decides_when_to_compact(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("a1", prompt_tokens=700),
        text_reply("a2", prompt_tokens=700),
        text_reply("SUMMARY"),
        text_reply("a3"),
    )
    session, config = await session_with_windows(tmp_path, provider, small=500, large=1000)
    large, small = config.models["large"], config.models["small"]
    await session.run_turn("one", model=large)
    await session.run_turn("two", model=large)
    assert summarizer_requests(provider) == []  # 703 tokens fit 80% of a 1000 window

    await session.run_turn("three", model=small)  # but not of a 500 window

    assert len(summarizer_requests(provider)) == 1
    compaction = (await session._stored_session.get_conversation()).compaction
    assert compaction is not None
    assert compaction.summary is not None
    assert compaction.summary.text == "<conversation_summary>\nSUMMARY\n</conversation_summary>"


async def test_a_larger_window_does_not_compact_what_a_smaller_one_would(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("a1", prompt_tokens=700),
        text_reply("a2", prompt_tokens=700),
        text_reply("a3"),
    )
    session, config = await session_with_windows(tmp_path, provider, small=500, large=1000)
    for text in ("one", "two", "three"):
        await session.run_turn(text, model=config.models["large"])

    assert summarizer_requests(provider) == []


async def test_the_summarizer_is_shown_capped_and_timed_out_tool_results_as_they_were_stored(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(
            ("c1", "repeat", '{"text": "ab", "times": 50}'),
            ("c2", "sleep_async", '{"seconds": 5}'),
        ),
        text_reply("Done.", prompt_tokens=30),
        text_reply("Second.", prompt_tokens=50),
        text_reply("SUMMARY"),
        text_reply("Third."),
    )
    session, _ = await session_with_windows(
        tmp_path,
        provider,
        small=60,
        large=60,
        tool_fields={"repeat": {"max_result_chars": 10}, "sleep_async": {"timeout": 0.1}},
    )
    await session.run_turn("Run both")
    await session.run_turn("Again")

    await session.run_turn("Third")

    [request] = summarizer_requests(provider)
    transcript = request["messages"][1]["content"]
    assert 'assistant called repeat({"text":"ab","times":50}) [c1]' in transcript
    assert "tool result [c1]: ababababab\n[truncated: showing 10 of 100 characters]" in transcript
    assert (
        "tool error [c2]: ToolFailedError: Cannot run tool: timed out after 0.1 seconds"
        in transcript
    )


async def test_failed_turns_do_not_count_as_turns_to_keep_or_to_summarize(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        text_reply("a1", prompt_tokens=700),
        text_reply("half", finish="length", prompt_tokens=700),
        text_reply("a3", prompt_tokens=700),
    )
    session, _ = await session_with_windows(tmp_path, provider, small=500, large=500)
    await session.run_turn("one")
    with pytest.raises(Exception, match="cut off"):
        await session.run_turn("two")

    await session.run_turn("three")  # one finished Turn only: nothing old enough to summarize

    assert summarizer_requests(provider) == []
