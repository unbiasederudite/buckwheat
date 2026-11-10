"""The answered model id, checked against the real LiteLLM talking to a local fake provider."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from agent.agents.langgraph import LangGraphAgent
from agent.ledger import SpendLedger
from agent.messages import Message, TextPart
from agent.model import Model
from agent.usage import Usage
from fakes import make_manager

OMITTED = object()
USER = Message(role="user", parts=[TextPart(text="hi")])


class FakeProvider:
    """A local OpenAI-compatible server that names whatever model it is told to."""

    def __init__(self) -> None:
        self.answers: list[Any] = [OMITTED]
        self.requests = 0
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("content-length", 0)))
                body: dict[str, Any] = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "hello"},
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                }
                reply_model = provider.answers[min(provider.requests, len(provider.answers) - 1)]
                provider.requests += 1
                if reply_model is not OMITTED:
                    body["model"] = reply_model
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeProvider]:
    for variable in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "AZURE_AI_API_KEY",
        "FIREWORKS_AI_API_KEY",
        "HOSTED_VLLM_API_KEY",
    ):
        monkeypatch.setenv(variable, "not-a-real-key")
    server = FakeProvider()
    yield server
    server.close()


@pytest.fixture(params=["complete", "acomplete"])
def method(request: pytest.FixtureRequest) -> str:
    return str(request.param)


async def answered_model_id(
    provider: FakeProvider, method: str, requested_model_id: str, replied_model: Any
) -> str:
    provider.answers = [replied_model]
    model = Model(
        litellm_model_id=requested_model_id,
        litellm_params={"api_base": provider.url, "num_retries": 0, "timeout": 10},
    )
    spend_ledger = SpendLedger()
    if method == "complete":
        model.complete("Be brief.", [USER], spend_ledger=spend_ledger)
    else:
        await model.acomplete("Be brief.", [USER], spend_ledger=spend_ledger)
    [answered_model_id] = spend_ledger.spend
    return answered_model_id


@pytest.mark.parametrize(
    ("requested_model_id", "replied_model", "expected"),
    [
        ("openai/gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        ("openai/gpt-4o", "gpt-4o", "gpt-4o"),
        ("gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        (
            "openai/ft:gpt-4o:org::abc",
            "ft:gpt-4o-2024-08-06:org::abc",
            "ft:gpt-4o-2024-08-06:org::abc",
        ),
        ("hosted_vllm/llama", "llama-x", "llama-x"),
        ("openrouter/openai/gpt-4o", "openai/gpt-4o-2024-08-06", "gpt-4o-2024-08-06"),
        ("openrouter/anthropic/claude-3.5-haiku", "anthropic/claude-3.5-haiku", "claude-3.5-haiku"),
        ("openai/foo/bar", "gpt-4o", "gpt-4o"),
        ("azure_ai/model_router/x", "gpt-4o", "gpt-4o"),
        ("azure_ai/model_router/x", "azure_ai/gpt-4o", "gpt-4o"),
        ("fireworks_ai/accounts/fireworks/models/llama", "llama-x", "llama-x"),
    ],
    ids=[
        "openai_dated_name",
        "openai_same_name",
        "bare_requested_id",
        "fine_tuned",
        "hosted_vllm",
        "openrouter_drops_the_inner_provider",
        "openrouter_other_vendor",
        "nested_requested_id",
        "azure_router_prefixes_itself",
        "azure_router_doubles_the_prefix",
        "fireworks_prefixes_itself",
    ],
)
async def test_the_answered_id_is_the_model_name_without_any_provider_prefix(
    provider: FakeProvider, method: str, requested_model_id: str, replied_model: str, expected: str
) -> None:
    assert await answered_model_id(provider, method, requested_model_id, replied_model) == expected


@pytest.mark.parametrize("replied_model", [OMITTED, None, ""], ids=["omitted", "null", "empty"])
@pytest.mark.parametrize(
    ("requested_model_id", "expected"),
    [
        ("openai/gpt-4o", "gpt-4o"),
        ("gpt-4o", "gpt-4o"),
        ("hosted_vllm/llama", "llama"),
        ("openrouter/openai/gpt-4o", "gpt-4o"),
    ],
)
async def test_a_provider_that_names_no_model_leaves_the_name_of_the_requested_one(
    provider: FakeProvider, method: str, requested_model_id: str, expected: str, replied_model: Any
) -> None:
    assert await answered_model_id(provider, method, requested_model_id, replied_model) == expected


def real_litellm_manager(provider: FakeProvider, entrypoint: str) -> Any:
    agent = LangGraphAgent(instructions="Be brief.", model_name="small", entrypoint=entrypoint)
    params = {"api_base": provider.url, "num_retries": 0, "timeout": 10}
    model = Model(litellm_model_id="openai/gpt-4o", litellm_params=params)
    return make_manager(agent, models={"small": model})


async def test_a_turn_records_the_requested_model_and_the_model_that_answered(
    provider: FakeProvider,
) -> None:
    provider.answers = ["gpt-4o-2024-08-06"]
    session = await real_litellm_manager(provider, "sample_graphs:build_single").create_session(
        "helper"
    )

    turn = await session.send_turn("hi")

    assert turn.requested_model_id == "openai/gpt-4o"
    assert list(turn.spend) == ["gpt-4o-2024-08-06"]
    assert turn.usage == Usage(input_tokens=5, output_tokens=2)
    assert turn.cost.usd == pytest.approx(5 * 2.5e-6 + 2 * 1e-5)


async def test_a_turn_whose_calls_are_answered_by_different_models_keeps_each_apart(
    provider: FakeProvider,
) -> None:
    provider.answers = ["gpt-4o-mini-2024-07-18", "gpt-4o-2024-08-06"]
    session = await real_litellm_manager(provider, "sample_graphs:build_two_steps").create_session(
        "helper"
    )

    turn = await session.send_turn("hi")

    assert list(turn.spend) == ["gpt-4o-mini-2024-07-18", "gpt-4o-2024-08-06"]
    assert all(
        spend.usage == Usage(input_tokens=5, output_tokens=2) for spend in turn.spend.values()
    )
    mini, big = (spend.cost.usd for spend in turn.spend.values())
    assert mini == pytest.approx(5 * 1.5e-7 + 2 * 6e-7)
    assert big == pytest.approx(5 * 2.5e-6 + 2 * 1e-5)
    assert turn.cost.usd == pytest.approx((mini or 0) + (big or 0))


async def test_calls_answered_by_the_same_model_add_up_in_one_entry(provider: FakeProvider) -> None:
    provider.answers = ["gpt-4o-2024-08-06"]
    session = await real_litellm_manager(provider, "sample_graphs:build_two_steps").create_session(
        "helper"
    )

    turn = await session.send_turn("hi")

    assert list(turn.spend) == ["gpt-4o-2024-08-06"]
    assert turn.usage == Usage(input_tokens=10, output_tokens=4)
