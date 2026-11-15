"""Random conversations against a provider that behaves like a real one, with the invariants.

Each seed picks a configuration (windows, threshold, caps, limits) and a random run of steps:
plain turns, tool loops, provider failures, cut-off and refused replies, over-long messages,
model switches. After every step the invariants must hold. `FUZZ_SEEDS` sets how many seeds.
"""

import asyncio
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

from agent.exceptions import NotAllowedError, TurnFailedError
from agent.messages import Message
from agent.session import Session
from e2e_support import TOOL_LOOP, build_manager, make_config, tool_agent
from fakes import SUMMARY_INSTRUCTIONS
from fuzz_support import SmartProvider

STATS: Counter[str] = Counter()
SEEDS = int(os.environ.get("FUZZ_SEEDS", "12"))
STEPS = 14
MARKER_FAILURES = {
    "<fail>": "InternalServerError",
    "<cut>": "cut off by the token limit",
    "<filter>": "withheld by the provider",
}


@dataclass
class Setup:
    window_small: int
    window_large: int
    threshold: float
    keep_recent_turns: int
    max_user_message_chars: int | None
    max_result_chars: int | None
    max_model_calls: int | None
    summary_failure_rate: float
    max_rounds: int
    switch_models: bool


def safe_setup(rng: random.Random) -> Setup:
    """Limits and margins that together keep a Turn inside the window, with one model window."""
    window = rng.choice([1500, 1800])
    return Setup(
        window,
        window,
        rng.choice([0.5, 0.6]),
        rng.choice([1, 2]),
        200,
        120,
        4,
        rng.choice([0.0, 0.2]),
        5,
        False,
    )


def risky_setup(rng: random.Random) -> Setup:
    """Loose limits, a high threshold and two different windows: overflow can happen."""
    return Setup(
        rng.choice([500, 700]),
        rng.choice([1000, 1400]),
        rng.choice([0.8, 0.9]),
        rng.choice([1, 2, 3]),
        rng.choice([None, 400]),
        rng.choice([None, 400]),
        rng.choice([None, 8]),
        rng.choice([0.0, 0.2]),
        6,
        True,
    )


def make_step(rng: random.Random, setup: Setup, step: int) -> tuple[str, str]:
    """One step: the user's text, and the marker that decides how the provider behaves."""
    kind = rng.choices(
        ["plain", "chain", "fail", "cut", "filter", "long"], weights=[40, 30, 6, 6, 4, 8]
    )[0]
    filler = (
        "x" * rng.randint(0, 60) + f"#{step}"
    )  # Unique, so that it can be found in the history.
    if kind == "chain":
        return f"{filler} <chain:{rng.randint(1, setup.max_rounds)}:{rng.randint(1, 100)}>", kind
    if kind in ("fail", "cut", "filter"):
        return f"{filler} <{kind}>", kind
    if kind == "long":
        return "L" * rng.randint(150, 600) + f"#{step}", kind
    return filler, kind


async def run_seed(tmp_path: Path, seed: int, make_setup) -> None:  # type: ignore[no-untyped-def]
    rng = random.Random(seed)  # noqa: S311
    setup: Setup = make_setup(rng)
    provider = SmartProvider(
        {"gpt-4o-mini": setup.window_small, "gpt-4o": setup.window_large},
        SUMMARY_INSTRUCTIONS,
        rng,
        setup.summary_failure_rate,
    )
    try:
        agent = {**tool_agent(["repeat"], TOOL_LOOP), "max_model_calls": setup.max_model_calls}
        agent = {key: value for key, value in agent.items() if value is not None}
        compaction = {
            "type": "summarize",
            "model_name": "small",
            "instructions": SUMMARY_INSTRUCTIONS,
            "threshold": setup.threshold,
            "keep_recent_turns": setup.keep_recent_turns,
        }
        limits = {"max_user_message_chars": setup.max_user_message_chars}
        tool_fields = (
            {}
            if setup.max_result_chars is None
            else {"repeat": {"max_result_chars": setup.max_result_chars}}
        )
        config = make_config(
            provider.scripted,
            agents={"assistant": agent},
            compaction=compaction,
            limits={key: value for key, value in limits.items() if value is not None},
            tool_fields=tool_fields,
        )
        config["models"]["small"]["context_window"] = setup.window_small
        config["models"]["large"]["context_window"] = setup.window_large
        session = await build_manager(tmp_path, config).create_session("assistant")
        for step in range(STEPS):
            text, kind = make_step(rng, setup, step)
            model = rng.choice(["small", "large"]) if setup.switch_models else "small"
            await run_step(session, provider, setup, text, kind, model, f"seed {seed} step {step}")
        assert provider.problems == [], f"seed {seed}: {provider.problems[:3]}"
        if make_setup is safe_setup:
            assert provider.overflows == [], f"seed {seed}: overflow {provider.overflows}"
        STATS.update(provider.stats)
    finally:
        provider.close()


async def run_step(
    session: Session,
    provider: SmartProvider,
    setup: Setup,
    text: str,
    kind: str,
    model: str,
    where: str,
) -> None:
    memory = session._memory
    session_id = session.session_id
    history_before = await session.history()
    context_before = await memory.get_context_tokens(session_id)
    requests_before = len(provider.requests)
    summaries_before = provider.summary_requests
    cap = setup.max_user_message_chars
    turn = None
    refused = None
    failure = ""
    try:
        turn = await session.send_turn(text, requested_model_name=model)
    except NotAllowedError as error:
        refused = error
    except TurnFailedError as error:
        failure = str(error)
    if refused is not None:
        # a message over the cap is refused before anything runs, and only then
        assert cap is not None, where
        assert len(text) > cap, where
        assert str(refused).startswith("Cannot send message: "), where
        assert len(provider.requests) == requests_before, where
        assert await session.history() == history_before, where
        provider.stats["message over the cap"] += 1
        return
    sent = provider.requests[requests_before:]
    stats = provider.stats
    stats["steps"] += 1
    stats["success" if turn is not None else "failure"] += 1
    stats["compactions"] += provider.summary_requests - summaries_before
    stats["tool rounds"] += sum(1 for r in sent if r["messages"][-1]["role"] == "tool")
    stats["truncated results"] += sum(
        1
        for r in sent[-1:]
        for m in r["messages"]
        if m["role"] == "tool" and "[truncated" in m["content"]
    )
    stats["overflows"] = len(provider.overflows)
    if failure:
        stats["failed: " + failure.split(":")[0]] += 1
        if "calls made in this Turn" in failure:
            stats["model-call limit hit"] += 1
        if "ContextWindowExceededError" in failure:
            stats["context overflow"] += 1
        if "cut off" in failure:
            stats["cut off"] += 1
        if "withheld" in failure:
            stats["withheld"] += 1

    # 1. a message over the cap is never accepted, one within it never refused
    assert cap is None or len(text) <= cap, f"{where}: an over-long message ran"

    # 2. the Agent's model calls in a Turn stay within its limit (the summary is not counted)
    agent_calls = [r for r in sent if r["messages"][0]["content"] != SUMMARY_INSTRUCTIONS]
    if setup.max_model_calls is not None:
        assert len(agent_calls) <= setup.max_model_calls, f"{where}: {len(agent_calls)} calls"

    # 3. tool results are cut to the cap, with a marker
    if setup.max_result_chars is not None:
        for request in sent:
            for message in request["messages"]:
                if message["role"] == "tool":
                    assert len(message["content"]) <= setup.max_result_chars + 80, where

    # 4. the Session's usage is exactly what the provider billed
    usage = await session.usage()
    billed = provider.billed
    assert usage.input_tokens == sum(p for p, _ in billed), f"{where}: input tokens"
    assert usage.output_tokens == sum(c for _, c in billed), f"{where}: output tokens"

    history = await session.history()
    compacted = provider.summary_requests > summaries_before
    if turn is not None:
        # 5. a successful Turn is the end of the history, and its context size is the last call's
        own = [turn.user_message, *turn.response_messages]
        assert history[-len(own) :] == own, where
        assert turn.response_messages[-1].text, where
        prompt, completion = billed[-1]
        assert await memory.get_context_tokens(session_id) == prompt + completion, where
        assert not any(marker in text for marker in MARKER_FAILURES), f"{where}: {text[-20:]}"
    else:
        # 6. a failure says why, leaves the user's message out and the context size alone
        accepted = [
            *MARKER_FAILURES.values(),
            "ContextWindowExceededError",
            r"\d+ calls made in this Turn, the limit is \d+",
            "CompactionFailedError: Cannot compact history: ",
        ]
        assert any(re.search(pattern, failure) for pattern in accepted), f"{where}: {failure}"
        assert text not in [m.text for m in history if isinstance(m, Message)], where
        if not compacted:
            assert history == history_before, where
            assert await memory.get_context_tokens(session_id) == context_before, where
    # 7. the same Turn is stored whether it failed or not, and the Session still works
    turns = await memory.list_turns(session_id)
    assert turns, where
    assert (turns[-1].error_message is None) == (turn is not None), where


@pytest.mark.parametrize("seed", range(SEEDS))
async def test_safe_configurations_never_overflow_and_keep_every_invariant(
    tmp_path: Path, seed: int
) -> None:
    await run_seed(tmp_path, seed, safe_setup)


@pytest.mark.parametrize("seed", range(SEEDS))
async def test_risky_configurations_fail_cleanly_and_keep_every_invariant(
    tmp_path: Path, seed: int
) -> None:
    await run_seed(tmp_path, seed, risky_setup)


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")


def test_zz_the_random_runs_reached_every_path_they_are_meant_to_check() -> None:
    for path in (
        "success",
        "failure",
        "compactions",
        "tool rounds",
        "truncated results",
        "model-call limit hit",
        "context overflow",
        "cut off",
        "withheld",
        "message over the cap",
    ):
        assert STATS[path] > 0, f"the random runs never reached: {path}"


async def test_sessions_that_run_at_the_same_time_keep_their_own_usage_and_it_adds_up(
    tmp_path: Path,
) -> None:
    rng = random.Random(7)  # noqa: S311
    setup = safe_setup(rng)
    setup.window_small = setup.window_large = 600
    setup.threshold = 0.5
    provider = SmartProvider(
        {"gpt-4o-mini": setup.window_small, "gpt-4o": setup.window_large},
        SUMMARY_INSTRUCTIONS,
        rng,
    )
    try:
        agent = {**tool_agent(["repeat"], TOOL_LOOP), "max_model_calls": 6}
        compaction = {
            "type": "summarize",
            "model_name": "small",
            "instructions": SUMMARY_INSTRUCTIONS,
            "threshold": setup.threshold,
            "keep_recent_turns": 1,
        }
        config = make_config(
            provider.scripted,
            agents={"assistant": agent},
            compaction=compaction,
            limits={"max_user_message_chars": 200},
            tool_fields={"repeat": {"max_result_chars": 120}},
        )
        config["models"]["small"]["context_window"] = setup.window_small
        config["models"]["large"]["context_window"] = setup.window_large
        manager = build_manager(tmp_path, config)
        sessions = [await manager.create_session("assistant") for _ in range(5)]

        async def converse(session: Session, number: int) -> None:
            for step in range(6):
                suffix = f" <chain:2:{20 + number}>" if step % 2 else ""
                await session.send_turn(f"session {number} step {step}{suffix}")

        await asyncio.gather(*(converse(s, n) for n, s in enumerate(sessions)))

        usages = [await session.usage() for session in sessions]
        assert sum(u.input_tokens for u in usages) == sum(p for p, _ in provider.billed)
        assert sum(u.output_tokens for u in usages) == sum(c for _, c in provider.billed)
        assert all(u.input_tokens > 0 for u in usages)
        assert provider.problems == []
        assert provider.overflows == []
        assert provider.summary_requests > 0  # the conversations were long enough to compact
        for number, session in enumerate(sessions):
            mine = [m.text for m in await session.history()]
            assert not any(
                f"session {other} " in text
                for text in mine
                for other in range(5)
                if other != number
            )
    finally:
        provider.close()
