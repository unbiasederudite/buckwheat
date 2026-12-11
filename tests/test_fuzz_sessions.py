"""Random conversations against a provider that behaves like a real one, with the invariants.

Each seed picks a configuration (windows, threshold, caps) and a random run of steps:
plain turns, tool loops, provider failures, cut-off and refused replies, long messages,
model switches. After every step the invariants must hold. `FUZZ_SEEDS` sets how many seeds.
"""

import asyncio
import os
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from buckwheat.bootstrap import build_harness
from buckwheat.exceptions import TurnFailedError
from buckwheat.messages import Message
from buckwheat.model import Model
from e2e_support import TOOL_LOOP, build_from_file, load_from_file, make_config, tool_agent
from fakes import SUMMARY_INSTRUCTIONS, AgentSession, start_session
from fuzz_support import SmartProvider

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
    max_long_chars: int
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
        rng.choice([400, 600]),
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
        return "L" * rng.randint(150, setup.max_long_chars) + f"#{step}", kind
    return filler, kind


async def run_seed(
    tmp_path: Path, seed: int, make_setup: Callable[[random.Random], Setup]
) -> Counter[str]:
    """Run one random conversation and count the paths it went through."""
    rng = random.Random(seed)  # noqa: S311
    setup = make_setup(rng)
    run = f"{make_setup.__name__} seed {seed}"
    provider = SmartProvider(
        {"gpt-4o-mini": setup.window_small, "gpt-4o": setup.window_large},
        SUMMARY_INSTRUCTIONS,
        rng,
        setup.summary_failure_rate,
    )
    try:
        agent = {**tool_agent(["repeat"], TOOL_LOOP), "max_model_calls": setup.max_model_calls}
        agent = {key: value for key, value in agent.items() if value is not None}
        compactor = {
            "type": "summarize",
            "model": "small",
            "instructions": SUMMARY_INSTRUCTIONS,
            "threshold": setup.threshold,
            "keep_recent_turns": setup.keep_recent_turns,
        }
        tool_fields = (
            {}
            if setup.max_result_chars is None
            else {"repeat": {"max_result_chars": setup.max_result_chars}}
        )
        config = make_config(
            provider.scripted,
            agents={"assistant": agent},
            compactor=compactor,
            tool_fields=tool_fields,
        )
        config["models"]["small"]["context_window"] = setup.window_small
        config["models"]["large"]["context_window"] = setup.window_large
        loaded = load_from_file(tmp_path, config)
        session = await start_session(build_harness(loaded), loaded.agents["assistant"])
        for step in range(STEPS):
            text, kind = make_step(rng, setup, step)
            model_name = rng.choice(["small", "large"]) if setup.switch_models else "small"
            model = loaded.models[model_name]
            await run_step(session, provider, setup, text, kind, model, f"{run} step {step}")
        assert provider.problems == [], f"{run}: {provider.problems[:3]}"
        if make_setup is safe_setup:
            assert provider.overflows == [], f"{run}: overflow {provider.overflows}"
        return provider.stats
    finally:
        provider.close()


async def run_step(
    session: AgentSession,
    provider: SmartProvider,
    setup: Setup,
    text: str,
    kind: str,
    model: Model,
    where: str,
) -> None:
    stored = session._stored_session
    history_before = await session.messages()
    context_before = (await stored.get_conversation()).context_size
    requests_before = len(provider.requests)
    turns_before = (await stored.get_conversation()).turns
    billed_before = len(provider.billed)
    summaries_before = provider.summary_requests
    turn = None
    failure = ""
    try:
        turn = await session.run_turn(text, model=model)
    except TurnFailedError as error:
        failure = str(error)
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
    usage = await session.spend()
    billed = provider.billed
    assert usage.input_tokens == sum(p for p, _ in billed), f"{where}: input tokens"
    assert usage.output_tokens == sum(c for _, c in billed), f"{where}: output tokens"

    history = await session.messages()
    compaction = provider.summary_requests > summaries_before
    if turn is not None:
        # 5. a successful Turn is the end of the history, and its context size is the last call's
        own = [turn.user_message, *turn.response_messages]
        assert history[-len(own) :] == own, where
        assert turn.response_messages[-1].text, where
        prompt, completion = billed[-1]
        assert (await stored.get_conversation()).context_size == prompt + completion, where
        assert not any(marker in text for marker in MARKER_FAILURES), f"{where}: {text[-20:]}"
    else:
        # 6. a failure says why, leaves the user's message out and the context size alone
        accepted = [
            *MARKER_FAILURES.values(),
            "ContextWindowExceededError",
            r"\d+ calls made in this Turn, the limit is \d+",
            "CompactorFailedError: Cannot compact conversation (Caused by ",
        ]
        assert any(re.search(pattern, failure) for pattern in accepted), f"{where}: {failure}"
        assert text not in [m.text for m in history if isinstance(m, Message)], where
        if not compaction:
            assert history == history_before, where
            assert (await stored.get_conversation()).context_size == context_before, where
    # 7. a Turn is stored if it succeeded or if a model replied in it
    turns = (await stored.get_conversation()).turns
    if turn is not None:
        assert turns[-1].id == turn.id, where
    elif len(provider.billed) > billed_before:
        assert turns[-1].is_failed, where
        assert turns[-1].model_calls, where
    else:
        assert turns == turns_before, where


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")


async def test_random_conversations_keep_every_invariant_and_reach_every_path(
    tmp_path: Path,
) -> None:
    reached: Counter[str] = Counter()
    for make_setup in (safe_setup, risky_setup):
        for seed in range(SEEDS):
            reached.update(await run_seed(tmp_path, seed, make_setup))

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
    ):
        assert reached[path] > 0, f"the random runs never reached: {path}"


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
        compactor = {
            "type": "summarize",
            "model": "small",
            "instructions": SUMMARY_INSTRUCTIONS,
            "threshold": setup.threshold,
            "keep_recent_turns": 1,
        }
        config = make_config(
            provider.scripted,
            agents={"assistant": agent},
            compactor=compactor,
            tool_fields={"repeat": {"max_result_chars": 120}},
        )
        config["models"]["small"]["context_window"] = setup.window_small
        config["models"]["large"]["context_window"] = setup.window_large
        harness, loaded = build_from_file(tmp_path, config)
        sessions = [await start_session(harness, loaded.agents["assistant"]) for _ in range(5)]

        async def converse(session: AgentSession, number: int) -> None:
            for step in range(6):
                suffix = f" <chain:2:{20 + number}>" if step % 2 else ""
                await session.run_turn(f"session {number} step {step}{suffix}")

        await asyncio.gather(*(converse(s, n) for n, s in enumerate(sessions)))

        usages = [await session.spend() for session in sessions]
        assert sum(u.input_tokens for u in usages) == sum(p for p, _ in provider.billed)
        assert sum(u.output_tokens for u in usages) == sum(c for _, c in provider.billed)
        assert all(u.input_tokens > 0 for u in usages)
        assert provider.problems == []
        assert provider.overflows == []
        assert provider.summary_requests > 0  # the conversations were long enough to compact
        for number, session in enumerate(sessions):
            mine = [m.text for m in await session.messages()]
            assert not any(
                f"session {other} " in text
                for text in mine
                for other in range(5)
                if other != number
            )
    finally:
        provider.close()
