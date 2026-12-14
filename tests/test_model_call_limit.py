"""An Agent's limit on the model calls of one Turn, counted by the CompletionRunner."""

import asyncio

import litellm
import pytest

import sample_graphs
from buckwheat.exceptions import ModelFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRequest, CompletionRunner, Model
from e2e_support import Scripted, make_agent, make_model, wait_until
from fakes import fake_litellm, litellm_response, make_session, run_completion, within
from scripted_provider import text_reply

HI = [Message(role="user", parts=[TextPart(text="hi")])]
MODEL = Model(litellm_id="openai/gpt-4o")


async def test_a_call_over_the_limit_is_refused_before_it_is_sent_and_the_earlier_spend_stays(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("one"))
    runner = CompletionRunner().with_model_call_budget(1)

    async def call() -> Message:
        request = CompletionRequest(MODEL, "Be brief.", HI)
        return (await run_completion(runner, request, method)).message

    await call()
    with pytest.raises(
        ModelFailedError,
        match=r"^Cannot call model: 1 calls made, the limit is 1 \('max_model_calls'\)$",
    ):
        await call()

    assert len(requests) == 1
    assert len(runner.model_calls) == 1  # the one call that was made is on the record


async def test_a_call_that_failed_does_not_use_up_the_limit(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    def down(**_: object) -> object:
        raise RuntimeError("down")

    async def adown(**_: object) -> object:
        raise RuntimeError("down")

    monkeypatch.setattr(litellm, "completion", down)
    monkeypatch.setattr(litellm, "acompletion", adown)
    runner = CompletionRunner().with_model_call_budget(1)

    for _ in range(2):  # the second call is not refused with "calls made"
        with pytest.raises(RuntimeError, match="down"):
            await run_completion(runner, CompletionRequest(MODEL, "Be brief.", HI), method)


async def test_parallel_nodes_that_call_at_the_same_moment_can_pass_the_limit_by_their_number(
    scripted: Scripted,
) -> None:
    """Documented limit: calls are counted when they finish, so two that start together both run."""
    provider = scripted(text_reply("one", hold=True), text_reply("two", hold=True))
    agent = make_agent(
        make_model(provider), entrypoint=sample_graphs.build_parallel_sync, max_model_calls=1
    )
    session = await make_session(agent)

    task = asyncio.create_task(session.run_turn("Go"))
    await wait_until(lambda: len(provider.requests) == 2)  # both started, neither is recorded
    provider.release()
    turn = await within(task)

    assert turn.response_messages


async def test_a_runner_with_a_budget_counts_only_the_calls_made_after_it_and_keeps_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, *[litellm_response("one")] * 3)
    runner = CompletionRunner()
    await runner.arun(CompletionRequest(MODEL, "Summarize.", HI))

    limited = runner.with_model_call_budget(1)
    await limited.arun(CompletionRequest(MODEL, "Be brief.", HI))
    with pytest.raises(ModelFailedError, match="1 calls made"):
        await limited.arun(CompletionRequest(MODEL, "Be brief.", HI))
    await runner.arun(CompletionRequest(MODEL, "No limit.", HI))

    assert len(requests) == 3
    assert len(runner.model_calls) == 3  # the first, the limited one and the last
