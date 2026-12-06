"""Compaction through the whole stack with many settings: windows, thresholds, models."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from buckwheat.session import Session
from e2e_support import TOOL_LOOP, harness_from_config, make_config, tool_agent
from fakes import SUMMARY_INSTRUCTIONS
from fuzz_support import SmartProvider, provider_for

pytestmark = pytest.mark.usefixtures("fake_api_key")

TURNS = 12
PLAIN_TEXT = "tell me something about the number {n} please"  # about 12 tokens
OVERFLOW = "ContextWindowExceededError"


async def open_session(
    tmp_path: Path,
    provider: SmartProvider,
    *,
    small: int,
    large: int | None = None,
    threshold: float = 0.8,
    keep: int = 1,
    summarizer: str = "small",
    summarizer_window: int | None = None,
    compaction_params: dict[str, Any] | None = None,
) -> Session:
    compaction = {
        "type": "summarize",
        "model_name": summarizer,
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": threshold,
        "keep_recent_turns": keep,
        **({"model_params": compaction_params} if compaction_params else {}),
    }
    config = make_config(
        provider.scripted,
        agents={"assistant": tool_agent(["repeat"], TOOL_LOOP)},
        compaction=compaction,
    )
    config["models"]["small"]["context_window"] = small
    config["models"]["large"]["context_window"] = large or small
    if summarizer_window is not None:
        config["models"][summarizer]["context_window"] = summarizer_window
    return await harness_from_config(tmp_path, config).create_session("assistant")


async def summary_started(provider: SmartProvider, after: int) -> None:
    """Wait until the provider has received one more summary request."""
    async with asyncio.timeout(5):
        while provider.summary_requests <= after:  # noqa: ASYNC110  (a thread, not an Event)
            await asyncio.sleep(0.01)


async def chat(session: Session, count: int = TURNS) -> list[str]:
    """Send plain Turns; return the failures (empty when every Turn completed)."""
    failures = []
    for n in range(count):
        try:
            await session.send_turn(PLAIN_TEXT.format(n=n))
        except TurnFailedError as error:
            failures.append(str(error))
    return failures


# --- the matrix: every combination of window, threshold and kept Turns ---

WINDOWS = [150, 400, 1500, 200_000]
THRESHOLDS = [0.01, 0.5, 0.8, 1.0]
KEEPS = [1, 2, 5, 50]


@pytest.mark.parametrize("keep", KEEPS)
@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("window", WINDOWS)
async def test_every_combination_keeps_the_chat_valid_and_the_billing_exact(
    tmp_path: Path, window: int, threshold: float, keep: int
) -> None:
    provider = provider_for(window, window)
    try:
        session = await open_session(
            tmp_path, provider, small=window, threshold=threshold, keep=keep
        )

        failures = await chat(session)
        usage = await session.usage()
        history = await session.history()

        # what a strict provider would refuse never happens
        assert provider.problems == []
        # every dollar and token the provider billed is on the Session, across compactions
        assert usage.input_tokens == sum(p for p, _ in provider.billed)
        assert usage.output_tokens == sum(c for _, c in provider.billed)
        # a Turn fails only by overflowing a window that the settings leave too little room in
        assert all(OVERFLOW in failure for failure in failures)
        if window == 200_000 or keep >= TURNS:
            assert provider.summary_requests == 0  # nothing to summarize: it fits, or all is recent
            assert len(history) == 2 * (TURNS - len(failures))
        if window >= 1500 and threshold <= 0.8 and keep <= 2:
            assert failures == []  # the settings leave room: no Turn may fail
        if provider.summary_requests:
            assert history[0].text.startswith("<conversation_summary>\n")
    finally:
        provider.close()


async def test_a_low_threshold_summarizes_every_turn_and_keeps_only_the_recent_ones(
    tmp_path: Path,
) -> None:
    provider = provider_for(10_000, 10_000)
    try:
        session = await open_session(tmp_path, provider, small=10_000, threshold=0.001, keep=2)

        assert await chat(session) == []

        # one summary, then the 2 kept Turns, then the new one, as messages: 1 + 2 * 3
        assert len(await session.history()) == 1 + 2 * 3
        assert provider.summary_requests == TURNS - 3  # from the 4th Turn on, one per Turn
    finally:
        provider.close()


async def test_a_threshold_of_one_waits_until_the_context_fills_the_whole_window(
    tmp_path: Path,
) -> None:
    provider = provider_for(300, 300)
    try:
        session = await open_session(tmp_path, provider, small=300, threshold=1.0, keep=1)

        failures = await chat(session)

        # it summarizes late, so the next request may no longer fit: that is the setting's risk
        assert provider.summary_requests >= 1 or failures
        assert all(OVERFLOW in failure for failure in failures)
    finally:
        provider.close()


# --- models and windows ---


async def test_a_model_the_library_does_not_know_needs_a_context_window_in_the_config(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    provider = provider_for(1000, 1000)
    try:
        config = make_config(
            provider.scripted,
            compaction={
                "type": "summarize",
                "model_name": "small",
                "instructions": SUMMARY_INSTRUCTIONS,
                "threshold": 0.8,
                "keep_recent_turns": 1,
            },
        )
        config["models"]["small"]["litellm_model_id"] = "openai/a-model-nobody-has-heard-of"
        session = await harness_from_config(tmp_path, config).create_session("plain")

        with pytest.raises(TurnFailedError) as caught:
            await session.send_turn("hello")

        assert str(caught.value) == (
            "CompactionFailedError: Cannot compact history (Caused by ConfigError)"
        )
        assert "Missing 'context_window'" in caplog.text  # the reason is in the log's traceback
        assert await session.history() == []
        assert provider.requests == []  # nothing was sent
    finally:
        provider.close()


async def test_the_summarizer_may_be_a_bigger_model_than_the_one_that_answers(
    tmp_path: Path,
) -> None:
    provider = provider_for(300, 5000)
    try:
        session = await open_session(
            tmp_path, provider, small=300, large=5000, summarizer="large", threshold=0.5
        )

        assert await chat(session) == []

        summarizer_calls = [r for r in provider.requests if r["model"] == "gpt-4o"]
        assert summarizer_calls
        assert all(r["messages"][0]["content"] == SUMMARY_INSTRUCTIONS for r in summarizer_calls)
    finally:
        provider.close()


async def test_a_summarizer_whose_window_cannot_hold_the_old_chat_fails_every_turn_from_then_on(
    tmp_path: Path,
) -> None:
    """Known limit: nothing checks that the summarizer's window holds what it must summarize."""
    provider = provider_for(300, 60)
    try:
        session = await open_session(
            tmp_path, provider, small=300, large=60, summarizer="large", threshold=0.5
        )

        failures = await chat(session)

        assert failures
        assert all(
            "CompactionFailedError: Cannot compact history (Caused by " in f for f in failures
        )
        assert all(OVERFLOW in f for f in failures)
        # the Turns before the first compaction completed; none after it did, and nothing was lost
        done = TURNS - len(failures)
        assert len(await session.history()) == 2 * done
    finally:
        provider.close()


async def test_a_summary_longer_than_what_it_replaces_still_works_but_summarizes_every_turn(
    tmp_path: Path,
) -> None:
    provider = provider_for(1500, 1500, summary_text="verbose " * 200)  # about 400 tokens
    try:
        session = await open_session(tmp_path, provider, small=1500, threshold=0.5, keep=1)

        failures = await chat(session)

        assert provider.problems == []
        assert all(OVERFLOW in failure for failure in failures)
        usage = await session.usage()
        assert usage.input_tokens == sum(p for p, _ in provider.billed)
    finally:
        provider.close()


# --- summary parameters ---


async def test_the_params_of_the_compaction_reach_only_the_summarizer(tmp_path: Path) -> None:
    provider = provider_for(300, 300)
    try:
        session = await open_session(
            tmp_path,
            provider,
            small=300,
            threshold=0.5,
            compaction_params={"temperature": 0, "max_tokens": 77},
        )

        await chat(session, 6)

        for request in provider.requests:
            is_summary = request["messages"][0]["content"] == SUMMARY_INSTRUCTIONS
            assert (request.get("max_tokens") == 77) is is_summary
    finally:
        provider.close()


# --- tools, concurrency and cancellation ---


async def test_old_tool_turns_are_summarized_as_text_and_the_next_request_is_valid(
    tmp_path: Path,
) -> None:
    provider = provider_for(1500, 1500)
    try:
        session = await open_session(tmp_path, provider, small=1500, threshold=0.05, keep=1)
        await session.send_turn("use the tool <chain:2:20>")

        assert await chat(session, 4) == []

        assert provider.problems == []
        summary_request = next(
            r for r in provider.requests if r["messages"][0]["content"] == SUMMARY_INSTRUCTIONS
        )
        transcript = summary_request["messages"][1]["content"]
        assert "assistant called repeat(" in transcript
        assert "tool result [" in transcript
        assert "tools" not in summary_request
    finally:
        provider.close()


async def test_sessions_compacting_at_the_same_time_do_not_mix_their_histories(
    tmp_path: Path,
) -> None:
    provider = provider_for(300, 300, summary_delay=0.05)
    try:
        sessions = []
        for index in range(4):
            (tmp_path / str(index)).mkdir()
            sessions.append(
                await open_session(tmp_path / str(index), provider, small=300, threshold=0.5)
            )

        async def talk(index: int, session: Session) -> None:
            for n in range(8):
                await session.send_turn(f"session {index} says number {n} please")

        await asyncio.gather(*(talk(i, s) for i, s in enumerate(sessions)))

        for index, session in enumerate(sessions):
            texts = [m.text for m in await session.history() if m.role == "user"]
            assert all(
                f"session {index}" in t or t.startswith("<conversation_summary>") for t in texts
            )
            assert texts[-1] == f"session {index} says number 7 please"
        assert provider.problems == []
    finally:
        provider.close()


async def test_a_second_turn_during_a_compaction_is_refused_and_the_first_finishes(
    tmp_path: Path,
) -> None:
    provider = provider_for(300, 300, summary_delay=0.4)
    try:
        session = await open_session(tmp_path, provider, small=300, threshold=0.3, keep=1)
        assert await chat(session, 3) == []
        summaries = provider.summary_requests
        first = asyncio.create_task(session.send_turn("a fourth message please"))
        await summary_started(provider, after=summaries)

        with pytest.raises(Exception, match=r"busy|running"):
            await session.send_turn("meanwhile")
        turn = await first

        assert turn.error_message is None
    finally:
        provider.close()


async def test_a_turn_cancelled_during_its_compaction_is_stored_as_failed_and_the_next_one_works(
    tmp_path: Path,
) -> None:
    provider = provider_for(300, 300, summary_delay=0.5)
    try:
        session = await open_session(tmp_path, provider, small=300, threshold=0.3, keep=1)
        assert await chat(session, 3) == []
        summaries = provider.summary_requests
        before = await session.history()
        usage_before = await session.usage()
        task = asyncio.create_task(session.send_turn("a fourth message please"))
        await summary_started(provider, after=summaries)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await session.history() == before
        [*_, cancelled] = await session._memory.list_turns(session.session_id)
        assert (cancelled.error_message, cancelled.spend) == ("CancelledError", {})
        assert await session.usage() == usage_before  # the summary call in flight was not billed
        provider.summary_delay = 0
        turn = await session.send_turn("a fifth message please")
        assert turn.error_message is None
    finally:
        provider.close()
