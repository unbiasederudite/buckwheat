"""Random conversations against a provider that behaves like a real one, with the invariants.

Each seed picks a scenario (windows, threshold, caps) and a random run of steps:
plain turns, tool loops, provider failures, cut-off and refused replies, long messages,
model switches. After every step the invariants must hold. `FUZZ_SEEDS` sets how many seeds;
they run in chunks, each of which must reach every path.
"""

import asyncio
import os
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import pytest

from buckwheat.exceptions import TurnFailedError
from buckwheat.model import Model
from e2e_support import make_agent, make_compactor, make_model
from error_support import chain_text
from fakes import SUMMARY_INSTRUCTIONS, AgentSession, make_session, python_tool
from fuzz_support import SmartProvider

pytestmark = pytest.mark.usefixtures("fake_api_key")

SEEDS = int(os.environ.get("FUZZ_SEEDS", "12"))
CHUNKS = 4  # Seeds are spread over this many tests, so that parallel workers share them.
MIN_SEEDS_FOR_EVERY_PATH = 12  # With fewer seeds, or uneven chunks, one may miss a rare path.
STEPS = 14
MARKER_FAILURES = {
    "<fail>": "InternalServerError",
    "<cut>": "cut off by the token limit",
    "<filter>": "withheld by the provider",
}


@dataclass
class Scenario:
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


def safe_scenario(rng: random.Random) -> Scenario:
    """Limits and margins that together keep a Turn inside the window, with one model window."""
    window = rng.choice([1500, 1800])
    return Scenario(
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


def risky_scenario(rng: random.Random) -> Scenario:
    """Loose limits, a high threshold and two different windows: overflow can happen."""
    return Scenario(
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


def make_step(rng: random.Random, scenario: Scenario, step: int) -> str:
    """One step: the user's text, with the marker that decides how the provider behaves."""
    kind = rng.choices(
        ["plain", "chain", "fail", "cut", "filter", "long"], weights=[40, 30, 6, 6, 4, 8]
    )[0]
    filler = (
        "x" * rng.randint(0, 60) + f"#{step}"
    )  # Unique, so that it can be found in the messages.
    if kind == "chain":
        return f"{filler} <chain:{rng.randint(1, scenario.max_rounds)}:{rng.randint(1, 100)}>"
    if kind in ("fail", "cut", "filter"):
        return f"{filler} <{kind}>"
    if kind == "long":
        return "L" * rng.randint(150, scenario.max_long_chars) + f"#{step}"
    return filler


async def run_seed(seed: int, make_scenario: Callable[[random.Random], Scenario]) -> Counter[str]:
    """Run one random conversation and count the paths it went through."""
    rng = random.Random(seed)  # noqa: S311
    scenario = make_scenario(rng)
    stats: Counter[str] = Counter()
    run = f"{make_scenario.__name__} seed {seed}"
    provider = SmartProvider(
        {"gpt-4o-mini": scenario.window_small, "gpt-4o": scenario.window_large},
        SUMMARY_INSTRUCTIONS,
        rng,
        scenario.summary_failure_rate,
    )
    try:
        small = make_model(provider.scripted, scenario.window_small)
        large = make_model(provider.scripted, scenario.window_large, "openai/gpt-4o")
        agent = make_agent(
            small,
            [python_tool("repeat", max_result_chars=scenario.max_result_chars)],
            max_model_calls=scenario.max_model_calls,
            compactor=make_compactor(
                small,
                threshold=scenario.threshold,
                keep_recent_turns=scenario.keep_recent_turns,
            ),
        )
        session = await make_session(agent)
        for step in range(STEPS):
            text = make_step(rng, scenario, step)
            model = rng.choice([small, large]) if scenario.switch_models else small
            where = f"{run} step {step}"
            await run_step(session, provider, scenario, text, model, where, stats)
        assert provider.problems == [], f"{run}: {provider.problems[:3]}"
        if make_scenario is safe_scenario:
            assert provider.overflows == [], f"{run}: overflow {provider.overflows}"
        return stats
    finally:
        provider.close()


async def run_step(
    session: AgentSession,
    provider: SmartProvider,
    scenario: Scenario,
    text: str,
    model: Model,
    where: str,
    stats: Counter[str],
) -> None:
    messages_before = await session.get_messages()
    context_before = (await session.get_conversation()).context_size
    requests_before = len(provider.requests)
    turns_before = (await session.get_conversation()).turns
    billed_before = len(provider.billed)
    summaries_before = provider.summary_requests
    turn = None
    failure = ""
    try:
        turn = await session.run_turn(text, model=model)
    except TurnFailedError as error:
        failure = chain_text(error)
    sent = provider.requests[requests_before:]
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
    if failure:
        stats["failed: " + failure.split(":")[0]] += 1
        if "calls made" in failure:
            stats["model-call limit hit"] += 1
        if "ContextWindowExceededError" in failure:
            stats["context overflow"] += 1
        if "cut off" in failure:
            stats["cut off"] += 1
        if "withheld" in failure:
            stats["withheld"] += 1

    # the Agent's model calls in a Turn stay within its limit (the summary is not counted)
    agent_calls = [r for r in sent if r["messages"][0]["content"] != SUMMARY_INSTRUCTIONS]
    if scenario.max_model_calls is not None:
        assert len(agent_calls) <= scenario.max_model_calls, f"{where}: {len(agent_calls)} calls"

    # tool results are cut to the cap, with a marker
    if scenario.max_result_chars is not None:
        for request in sent:
            for message in request["messages"]:
                if message["role"] == "tool":
                    assert len(message["content"]) <= scenario.max_result_chars + 80, where

    # the Session's spend is exactly what the provider billed
    spend = await session.get_spend()
    billed = provider.billed
    assert spend.input_tokens == sum(p for p, _ in billed), f"{where}: input tokens"
    assert spend.output_tokens == sum(c for _, c in billed), f"{where}: output tokens"

    messages = await session.get_messages()
    compaction = provider.summary_requests > summaries_before
    if turn is not None:
        # a successful Turn is the end of the messages, and its context size is the last call's
        own = [turn.user_message, *turn.response_messages]
        assert messages[-len(own) :] == own, where
        assert turn.response_messages[-1].text, where
        prompt, completion = billed[-1]
        assert (await session.get_conversation()).context_size == prompt + completion, where
        assert not any(marker in text for marker in MARKER_FAILURES), f"{where}: {text[-20:]}"
    else:
        # a failure says why, leaves the user's message out and the context size alone
        accepted = [
            *MARKER_FAILURES.values(),
            "ContextWindowExceededError",
            r"\d+ calls made, the limit is \d+",
            "CompactorFailedError: Cannot compact conversation",
        ]
        assert any(re.search(pattern, failure) for pattern in accepted), f"{where}: {failure}"
        assert text not in [m.text for m in messages], where
        if not compaction:
            assert messages == messages_before, where
            assert (await session.get_conversation()).context_size == context_before, where
    # a Turn is stored if it succeeded or if a model replied in it
    turns = (await session.get_conversation()).turns
    if turn is not None:
        assert turns[-1].id == turn.id, where
    elif len(provider.billed) > billed_before:
        assert turns[-1].is_failed, where
        assert turns[-1].model_calls, where
    else:
        assert turns == turns_before, where


@pytest.mark.parametrize("chunk", range(CHUNKS))
async def test_random_conversations_keep_every_invariant_and_reach_every_path(chunk: int) -> None:
    per_chunk = -(-SEEDS // CHUNKS)
    reached: Counter[str] = Counter()
    for make_scenario in (safe_scenario, risky_scenario):
        for seed in range(chunk * per_chunk, min(SEEDS, (chunk + 1) * per_chunk)):
            reached.update(await run_seed(seed, make_scenario))

    if SEEDS % CHUNKS != 0 or SEEDS < MIN_SEEDS_FOR_EVERY_PATH:
        return  # chunks of other sizes may be too small to reach a rare path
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
        assert reached[path] > 0, f"chunk {chunk} of the random runs never reached: {path}"


async def test_sessions_that_run_at_the_same_time_keep_their_own_spend_and_it_adds_up() -> None:
    window = 600
    provider = SmartProvider(
        {"gpt-4o-mini": window, "gpt-4o": window},
        SUMMARY_INSTRUCTIONS,
        random.Random(7),  # noqa: S311
    )
    try:
        model = make_model(provider.scripted, window)
        agent = make_agent(
            model,
            [python_tool("repeat", max_result_chars=120)],
            max_model_calls=6,
            compactor=make_compactor(model, threshold=0.5),
        )
        sessions = [await make_session(agent) for _ in range(5)]

        async def converse(session: AgentSession, number: int) -> None:
            for step in range(6):
                suffix = f" <chain:2:{20 + number}>" if step % 2 else ""
                await session.run_turn(f"session {number} step {step}{suffix}")

        await asyncio.gather(*(converse(s, n) for n, s in enumerate(sessions)))

        spends = [await session.get_spend() for session in sessions]
        assert sum(one.input_tokens for one in spends) == sum(p for p, _ in provider.billed)
        assert sum(one.output_tokens for one in spends) == sum(c for _, c in provider.billed)
        assert all(one.input_tokens > 0 for one in spends)
        assert provider.problems == []
        assert provider.overflows == []
        assert provider.summary_requests > 0  # the conversations were long enough to compact
        for number, session in enumerate(sessions):
            mine = [m.text for m in await session.get_messages()]
            assert not any(
                f"session {other} " in text
                for text in mine
                for other in range(5)
                if other != number
            )
    finally:
        provider.close()
