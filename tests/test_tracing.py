"""Tests for the spans of the library, read from OpenTelemetry's in-memory exporter."""

import asyncio
import functools
import logging
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, override

import litellm
import pytest
from examples.quick_start.graph import build_graph
from litellm.integrations.otel import LLMRequestParams
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from pydantic import BaseModel

from buckwheat import (
    Agent,
    CompletionRequest,
    CompletionRunner,
    Message,
    Model,
    TextPart,
    Tool,
    Turn,
    TurnFailedError,
)
from buckwheat.agents.langchain import LangChainAgent, LangChainTool
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.tools.python import PythonTool
from fakes import (
    COMPACTOR_SETTINGS,
    AgentSession,
    FakeCompactor,
    fake_litellm,
    litellm_response,
    litellm_tool_call,
    make_session,
    python_tool,
    within,
)
from sample_graphs import build_single_sync

# OpenTelemetry takes one global provider per process.
_EXPORTER = InMemorySpanExporter()
_PROVIDER = TracerProvider()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))


# Set on first use, not on import: collecting this file must not turn tracing on for other tests.
@functools.cache
def _set_provider() -> None:
    trace.set_tracer_provider(_PROVIDER)


@pytest.fixture
def spans() -> InMemorySpanExporter:
    _set_provider()
    _EXPORTER.clear()
    return _EXPORTER


def get_span(spans: InMemorySpanExporter, name: str) -> ReadableSpan:
    """Get the only finished span with the name."""
    [span] = [span for span in spans.get_finished_spans() if span.name == name]
    return span


def get_attributes(spans: InMemorySpanExporter, name: str) -> Mapping[str, Any]:
    """Get the attributes of the only finished span with the name."""
    return get_span(spans, name).attributes or {}


def make_model(**fields: Any) -> Model:
    """Make a Model, `openai/gpt-6-luna` unless given another id."""
    return Model(**{"litellm_id": "openai/gpt-6-luna", **fields})


async def run_turn(model: Model | None = None, **fields: Any) -> tuple[AgentSession, Turn]:
    """Run one Turn of a LangChain Agent named `helper` in a new Session."""
    agent = LangChainAgent(name="helper", instructions="Help.", model=model or make_model())
    session = await make_session(agent)
    return session, await session.run_turn("Question?", **fields)


async def test_a_turn_is_one_agent_span(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(
        monkeypatch, litellm_response(prompt_tokens=7, completion_tokens=3, response_cost=0.5)
    )

    session, turn = await run_turn()

    span = get_span(spans, "invoke_agent helper")
    assert span.kind == SpanKind.INTERNAL
    assert span.parent is None
    assert span.status.status_code == StatusCode.UNSET
    assert span.instrumentation_scope is not None
    assert span.instrumentation_scope.name == "buckwheat"
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "helper",
        "gen_ai.conversation.id": session.id,
        "gen_ai.usage.input_tokens": 7,
        "gen_ai.usage.output_tokens": 3,
        "buckwheat.turn.id": turn.id,
        "buckwheat.cost_usd": 0.5,
        "buckwheat.requested_litellm_id": "openai/gpt-6-luna",
    }


async def test_a_failed_turn_marks_its_span_without_the_error_message(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(**_: object) -> None:
        msg = "secret words"
        raise KeyError(msg)

    monkeypatch.setattr(litellm, "acompletion", fail)

    with pytest.raises(TurnFailedError):
        await run_turn()

    span = get_span(spans, "invoke_agent helper")
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert (span.attributes or {})["error.type"] == "buckwheat.exceptions.AgentFailedError"
    for finished in spans.get_finished_spans():
        assert not finished.events
        assert "secret words" not in finished.to_json()


async def test_a_cancelled_turn_marks_its_span(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = asyncio.Event()

    async def hang(**_: object) -> None:
        called.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(litellm, "acompletion", hang)
    turn = asyncio.create_task(run_turn())
    await within(called.wait())

    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    for name in ("chat gpt-6-luna", "invoke_agent helper"):
        span = get_span(spans, name)
        assert span.status.status_code == StatusCode.ERROR
        assert (span.attributes or {})["error.type"] == "asyncio.exceptions.CancelledError"


async def test_a_model_call_is_a_client_span_under_the_turn(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = SimpleNamespace(
        prompt_tokens=20,
        completion_tokens=9,
        prompt_tokens_details=SimpleNamespace(cached_tokens=8, cache_write_tokens=4),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
    )
    reply = litellm_response(usage=usage, responded_model="openai/gpt-6-luna-2", response_cost=0.5)
    reply.id = "response-1"
    fake_litellm(monkeypatch, reply)
    model = make_model(litellm_params={"temperature": 0, "max_tokens": 100})

    session, _ = await run_turn(model)

    turn_span = get_span(spans, "invoke_agent helper")
    assert (turn_span.attributes or {})["gen_ai.usage.output_tokens"] == 9  # reasoning included
    assert (turn_span.attributes or {})["gen_ai.usage.reasoning.output_tokens"] == 5
    span = get_span(spans, "chat gpt-6-luna")
    assert span.kind == SpanKind.CLIENT
    assert span.parent == get_span(spans, "invoke_agent helper").context
    assert span.status.status_code == StatusCode.UNSET
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openai",
        "gen_ai.request.model": "gpt-6-luna",
        "gen_ai.request.temperature": 0,
        "gen_ai.request.max_tokens": 100,
        "gen_ai.conversation.id": session.id,
        "gen_ai.response.model": "gpt-6-luna-2",
        "gen_ai.response.id": "response-1",
        "gen_ai.response.finish_reasons": ("stop",),
        "gen_ai.usage.input_tokens": 20,
        "gen_ai.usage.output_tokens": 9,
        "gen_ai.usage.reasoning.output_tokens": 5,
        "gen_ai.usage.cache_read.input_tokens": 8,
        "gen_ai.usage.cache_write.input_tokens": 4,
        "buckwheat.cost_usd": 0.5,
    }


@pytest.mark.parametrize(
    ("litellm_id", "provider", "model_id"),
    [
        ("bedrock/anthropic.claude-v2", "aws.bedrock", "anthropic.claude-v2"),
        ("openrouter/meta/llama", "openrouter", "meta/llama"),
        ("azure/deployment", "azure.ai.openai", "deployment"),
        ("ollama_chat/llama", "ollama_chat", "llama"),
        ("cohere_chat/command", "cohere", "command"),
        ("moonshot/kimi", "moonshot", "kimi"),
        ("mistral/large", "mistral_ai", "large"),
        ("vertex_ai_beta/gemini", "gcp.vertex_ai", "gemini"),
        ("gpt-6-luna", None, "gpt-6-luna"),
    ],
)
async def test_the_provider_is_read_from_the_litellm_id(
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    litellm_id: str,
    provider: str | None,
    model_id: str,
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_id=litellm_id))

    attributes = get_attributes(spans, f"chat {model_id}")
    assert attributes.get("gen_ai.provider.name") == provider
    # What the reply doesn't tell is left out, not written as zero.
    assert not [name for name in attributes if "reasoning" in name or "cache" in name]
    assert "buckwheat.cost_usd" not in attributes
    assert "buckwheat.cost_usd" not in get_attributes(spans, "invoke_agent helper")


# The first fails while its finish reason is read, the second only after that.
@pytest.mark.parametrize(
    "reply",
    [
        SimpleNamespace(**{**vars(litellm_response()), "choices": []}),
        litellm_response(finish_reason="length"),
    ],
    ids=["no choices", "cut off"],
)
async def test_an_unusable_response_fails_the_call_span_and_keeps_its_tokens(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, reply: SimpleNamespace
) -> None:
    fake_litellm(monkeypatch, reply)

    with pytest.raises(TurnFailedError):
        await run_turn()

    span = get_span(spans, "chat gpt-6-luna")
    attributes = span.attributes or {}
    assert span.status.status_code == StatusCode.ERROR
    assert attributes["error.type"] == "buckwheat.exceptions.ModelFailedError"
    assert attributes["gen_ai.usage.input_tokens"] == 7


@pytest.mark.parametrize("agent_class", [LangChainAgent, LangGraphAgent])
async def test_a_tool_call_is_a_span_with_the_id_of_the_call(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, agent_class: type[Agent]
) -> None:
    fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[litellm_tool_call("call-1", "add", '{"a": 2, "b": 3}')]),
        litellm_response("done"),
    )
    fields: dict[str, Any] = {"function": build_graph} if agent_class is LangGraphAgent else {}
    agent = agent_class(name="helper", instructions="Help.", model=make_model(), **fields)
    session = await make_session(agent)

    await session.run_turn("Question?", tools=[python_tool("add")])

    span = get_span(spans, "execute_tool add")
    assert span.kind == SpanKind.INTERNAL
    assert span.parent == get_span(spans, "invoke_agent helper").context
    assert dict(span.attributes or {}) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "add",
        "gen_ai.tool.type": "function",
        "gen_ai.tool.call.id": "call-1",
        "gen_ai.agent.name": "helper",
        "gen_ai.conversation.id": session.id,
    }


async def test_a_failed_tool_call_marks_its_span_but_not_the_turn(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[litellm_tool_call("call-1", "leaks_secret", "{}")]),
        litellm_response("done"),
    )

    await run_turn(tools=[python_tool("leaks_secret")])

    span = get_span(spans, "execute_tool leaks_secret")
    assert span.status.status_code == StatusCode.ERROR
    assert (span.attributes or {})["error.type"] == "buckwheat.exceptions.ToolFailedError"
    assert "hunter2" not in span.to_json()
    assert get_span(spans, "invoke_agent helper").status.status_code == StatusCode.UNSET


async def test_a_tool_called_outside_a_turn_has_no_ids_of_one(spans: InMemorySpanExporter) -> None:
    await python_tool("add").call({"a": 1, "b": 2})

    assert dict(get_attributes(spans, "execute_tool add")) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "add",
        "gen_ai.tool.type": "function",
    }


async def test_a_compaction_is_a_span_around_the_summary_call(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(
        monkeypatch,
        litellm_response("first"),
        litellm_response("second", prompt_tokens=900),
        litellm_response("summary"),
        litellm_response("third"),
    )
    compactor = SummarizeCompactor(**COMPACTOR_SETTINGS)
    agent = LangChainAgent(
        name="helper",
        instructions="Help.",
        model=make_model(context_window=1000),
        compactor=compactor,
    )
    session = await make_session(agent)
    await session.run_turn("Question?")
    await session.run_turn("Again?")
    spans.clear()

    await session.run_turn("Once more?")

    compaction_span = get_span(spans, "compaction")
    turn_span = get_span(spans, "invoke_agent helper")
    summary_call, reply_call = sorted(
        (span for span in spans.get_finished_spans() if span.name.startswith("chat ")),
        key=lambda span: span.start_time or 0,
    )
    assert compaction_span.parent == turn_span.context
    assert summary_call.parent == compaction_span.context
    assert reply_call.parent == turn_span.context
    assert (turn_span.attributes or {})["gen_ai.usage.input_tokens"] == 14  # both calls, 7 each
    assert dict(compaction_span.attributes or {}) == {
        "gen_ai.conversation.id": session.id,
        "buckwheat.compaction.turns_before": 2,
        "buckwheat.compaction.turns_after": 1,
    }


async def test_a_turn_without_compaction_has_no_compaction_span(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)
    agent = LangChainAgent(
        name="helper",
        instructions="Help.",
        model=make_model(context_window=1000),
        compactor=SummarizeCompactor(**COMPACTOR_SETTINGS),
    )
    session = await make_session(agent)

    await session.run_turn("Question?")

    assert not [span for span in spans.get_finished_spans() if span.name == "compaction"]


async def test_a_failed_compaction_marks_its_span_and_the_turn(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(
        monkeypatch,
        litellm_response("first"),
        litellm_response("second", prompt_tokens=900),
        litellm_response(finish_reason="length"),
    )
    agent = LangChainAgent(
        name="helper",
        instructions="Help.",
        model=make_model(context_window=1000),
        compactor=SummarizeCompactor(**COMPACTOR_SETTINGS),
    )
    session = await make_session(agent)
    await session.run_turn("Question?")
    await session.run_turn("Again?")
    spans.clear()

    with pytest.raises(TurnFailedError):
        await session.run_turn("Once more?")

    for name in ("compaction", "invoke_agent helper"):
        span = get_span(spans, name)
        assert (span.attributes or {})["error.type"] == "buckwheat.exceptions.CompactorFailedError"


async def test_every_log_of_a_turn_is_written_while_its_span_is_current(
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    record_debug_logs: None,
) -> None:
    # What `opentelemetry-instrumentation-logging` reads when a record is made.
    logged_span_ids: dict[str, int] = {}

    class Recorder(logging.Handler):
        @override
        def emit(self, record: logging.LogRecord) -> None:
            logged_span_ids[record.getMessage()] = (
                trace.get_current_span().get_span_context().span_id
            )

    logger = logging.getLogger("buckwheat")
    recorder = Recorder()
    fake_litellm(
        monkeypatch,
        litellm_response("first"),
        litellm_response(None, tool_calls=[litellm_tool_call("call-1", "add", '{"a": 2, "b": 3}')]),
        litellm_response("done"),
    )
    agent = LangChainAgent(
        name="helper",
        instructions="Help.",
        model=make_model(),
        compactor=FakeCompactor(after_turns=1),
    )
    session = await make_session(agent)
    await session.run_turn("First?")
    spans.clear()
    logger.addHandler(recorder)
    try:
        await session.run_turn("Question?", tools=[python_tool("add")])
    finally:
        logger.removeHandler(recorder)

    span_ids = {span.name: span.context.span_id for span in spans.get_finished_spans()}
    assert logged_span_ids["tool_call_finished"] == span_ids["execute_tool add"]
    assert logged_span_ids["compaction_finished"] == span_ids["compaction"]
    assert logged_span_ids["turn_finished"] == span_ids["invoke_agent helper"]
    assert logged_span_ids["turn_save_finished"] == span_ids["invoke_agent helper"]
    assert logged_span_ids["model_call_finished"] in {
        span.context.span_id for span in spans.get_finished_spans() if span.name.startswith("chat ")
    }


async def test_a_graph_node_in_a_thread_stays_in_the_trace(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)
    agent = LangGraphAgent(
        name="helper", instructions="Help.", model=make_model(), function=build_single_sync
    )
    session = await make_session(agent)

    await session.run_turn("Question?")

    assert (
        get_span(spans, "chat gpt-6-luna").parent == get_span(spans, "invoke_agent helper").context
    )


async def test_the_temperature_is_a_decimal_number(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_params={"temperature": 1}))

    temperature = get_attributes(spans, "chat gpt-6-luna")["gen_ai.request.temperature"]
    assert isinstance(temperature, float)


async def test_tool_calls_run_at_once_keep_their_own_ids(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = [
        litellm_tool_call("call-1", "add", '{"a": 1, "b": 2}'),
        litellm_tool_call("call-2", "leaks_secret", "{}"),
    ]
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=calls), litellm_response("done"))

    await run_turn(tools=[python_tool("add"), python_tool("leaks_secret")])

    for name, call_id in (("add", "call-1"), ("leaks_secret", "call-2")):
        attributes = get_attributes(spans, f"execute_tool {name}")
        assert attributes["gen_ai.tool.call.id"] == call_id
    assert "error.type" not in get_attributes(spans, "execute_tool add")


async def test_a_tool_that_calls_another_tool_does_not_pass_its_call_id_on(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    inner = python_tool("add")

    async def outer() -> str:
        """Call the other Tool."""
        return await inner.call({"a": 1, "b": 2})

    fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[litellm_tool_call("call-1", "outer", "{}")]),
        litellm_response("done"),
    )

    await run_turn(tools=[PythonTool(function=outer)])

    span = get_span(spans, "execute_tool add")
    assert span.parent == get_span(spans, "execute_tool outer").context
    assert "gen_ai.tool.call.id" not in (span.attributes or {})


async def test_a_tool_name_that_no_tool_could_have_is_not_recorded(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = [
        litellm_tool_call("call-1", "My number is 12", "{}"),
        litellm_tool_call("call-2", "made_up", "{}"),
    ]
    fake_litellm(monkeypatch, litellm_response(None, tool_calls=calls), litellm_response("done"))

    await run_turn()

    recorded_names = [
        (span.attributes or {}).get("buckwheat.tool_call_names")
        for span in spans.get_finished_spans()
    ]
    assert ("<invalid>", "made_up") in recorded_names
    assert "My number" not in "".join(span.to_json() for span in spans.get_finished_spans())


async def test_the_other_name_of_the_token_limit_is_recorded(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_params={"max_completion_tokens": 50}))

    attributes = get_attributes(spans, "chat gpt-6-luna")
    assert attributes["gen_ai.request.max_tokens"] == 50


async def test_a_cancelled_tool_call_marks_its_span(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()

    async def hang() -> str:
        """Never return."""
        started.set()
        await asyncio.Event().wait()
        return "never"

    fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[litellm_tool_call("call-1", "hang", "{}")]),
    )
    turn = asyncio.create_task(run_turn(tools=[PythonTool(function=hang)]))
    await within(started.wait())

    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    attributes = get_attributes(spans, "execute_tool hang")
    assert attributes["error.type"] == "asyncio.exceptions.CancelledError"


async def test_a_builtin_error_is_named_without_its_module(spans: InMemorySpanExporter) -> None:
    class Broken(Tool):
        """A Tool that raises an error of Python."""

        @property
        @override
        def description(self) -> str:
            return "Break."

        @property
        @override
        def input_schema(self) -> dict[str, Any]:
            return {"type": "object"}

        @override
        async def _call(self, arguments: Mapping[str, Any]) -> str:
            raise KeyError

    with pytest.raises(KeyError):
        await Broken(name="broken").call({})

    assert get_attributes(spans, "execute_tool broken")["error.type"] == "KeyError"


async def test_the_call_id_is_released_after_the_tool_ran(spans: InMemorySpanExporter) -> None:
    tool = python_tool("add")
    call = {"name": "add", "args": {"a": 1, "b": 2}, "id": "call-1", "type": "tool_call"}
    await LangChainTool(tool).ainvoke(call)
    spans.clear()

    await tool.call({"a": 1, "b": 2})

    assert "gen_ai.tool.call.id" not in get_attributes(spans, "execute_tool add")


async def test_the_turn_and_call_spans_name_what_was_asked_for_and_offered(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(tools=[python_tool("add")])

    turn_attributes = get_attributes(spans, "invoke_agent helper")
    call_attributes = get_attributes(spans, "chat gpt-6-luna")
    assert turn_attributes["buckwheat.requested_litellm_id"] == "openai/gpt-6-luna"
    assert turn_attributes["buckwheat.offered_tool_names"] == ("add",)
    assert call_attributes["buckwheat.offered_tool_names"] == ("add",)


async def test_a_turn_that_fails_before_a_model_call_still_names_what_it_was_given(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)
    agent = LangChainAgent(
        name="helper",
        instructions="Help.",
        model=make_model(),
        compactor=FakeCompactor(trigger_error=ValueError()),
    )
    session = await make_session(agent)

    with pytest.raises(TurnFailedError):
        await session.run_turn("Question?")

    turn_attributes = get_attributes(spans, "invoke_agent helper")
    assert turn_attributes["buckwheat.requested_litellm_id"] == "openai/gpt-6-luna"
    assert "buckwheat.offered_tool_names" not in turn_attributes


async def test_the_reasoning_effort_is_recorded_as_given(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_params={"reasoning_effort": "low", "api_key": "secret-key"}))

    span = get_span(spans, "chat gpt-6-luna")
    assert (span.attributes or {})["gen_ai.request.reasoning.level"] == "low"
    assert "secret-key" not in "".join(span.to_json() for span in spans.get_finished_spans())


async def test_the_cache_tokens_of_a_turn_are_in_its_spend_and_logs_not_its_span(
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="buckwheat")
    # LiteLLM leaves the write count off the object when a provider gives none.
    prompt_tokens_details = [
        SimpleNamespace(cached_tokens=8, cache_write_tokens=4),
        SimpleNamespace(cached_tokens=2),
    ]
    replies = [
        litellm_response(
            None if index == 0 else "done",
            usage=SimpleNamespace(
                prompt_tokens=20,
                completion_tokens=3,
                prompt_tokens_details=details,
                completion_tokens_details=None,
            ),
            tool_calls=[litellm_tool_call("call-1", "add", '{"a": 1, "b": 2}')]
            if index == 0
            else None,
        )
        for index, details in enumerate(prompt_tokens_details)
    ]
    fake_litellm(monkeypatch, *replies)

    _, turn = await run_turn(tools=[python_tool("add")])

    assert (turn.spend.cache_read_tokens, turn.spend.cache_write_tokens) == (10, 4)
    assert turn.spend.input_tokens == 40  # the cache tokens are part of these
    logged = {
        record.getMessage(): record.__dict__
        for record in caplog.records
        if record.getMessage() in ("model_call_finished", "turn_finished")
    }
    assert logged["model_call_finished"]["cache_read_tokens"] == 2
    assert logged["model_call_finished"]["cache_write_tokens"] == 0
    assert logged["turn_finished"]["cache_read_tokens"] == 10
    assert logged["turn_finished"]["cache_write_tokens"] == 4
    attributes = get_attributes(spans, "invoke_agent helper")
    # OpenTelemetry lists the cache tokens on a model call's span, not on a Turn's.
    assert not [name for name in attributes if "cache" in name]


async def test_a_litellm_without_its_names_still_calls_the_model(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = fake_litellm(monkeypatch)
    # A later version may not have the module.
    monkeypatch.setitem(sys.modules, "litellm.integrations.otel", None)

    await run_turn(make_model(litellm_id="bedrock/claude"))

    assert requests
    attributes = get_attributes(spans, "chat claude")
    assert attributes["gen_ai.provider.name"] == "bedrock"


@pytest.mark.parametrize(
    ("litellm_id", "model_id"),
    [("meta-llama/llama", "meta-llama/llama"), ("openai/llama", "llama")],
)
async def test_the_provider_given_to_litellm_is_the_one_recorded(
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    litellm_id: str,
    model_id: str,
) -> None:
    fake_litellm(monkeypatch)
    litellm_params = {"custom_llm_provider": "openai"}

    await run_turn(make_model(litellm_id=litellm_id, litellm_params=litellm_params))

    attributes = get_attributes(spans, f"chat {model_id}")
    assert attributes["gen_ai.provider.name"] == "openai"
    assert attributes["gen_ai.request.model"] == model_id


# LiteLLM's parser fails on an infinite token limit; the two others it reads as they are.
@pytest.mark.parametrize(
    ("param", "value"),
    [("max_tokens", float("inf")), ("max_tokens", 10**400), ("temperature", float("nan"))],
    ids=["infinite", "too large", "not a number"],
)
async def test_a_param_a_span_cannot_hold_is_left_to_litellm(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, param: str, value: float
) -> None:
    requests = fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_params={param: value}))

    assert requests
    assert f"gen_ai.request.{param}" not in get_attributes(spans, "chat gpt-6-luna")


async def test_a_change_in_litellms_names_does_not_fail_the_call(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = fake_litellm(monkeypatch)

    def resolve_provider() -> str:  # as if a later LiteLLM asked for other arguments
        return "changed"

    monkeypatch.setattr("litellm.integrations.otel.resolve_provider", resolve_provider)

    await run_turn()

    assert requests
    assert get_attributes(spans, "chat gpt-6-luna")["gen_ai.provider.name"] == "openai"


async def test_a_synchronous_call_describes_its_response_on_its_span(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)
    question = Message(role="user", parts=[TextPart(text="Alone?")])

    CompletionRunner().run(CompletionRequest(make_model(), "Help.", [question]))

    attributes = get_attributes(spans, "chat gpt-6-luna")
    assert attributes["gen_ai.usage.input_tokens"] == 7
    assert attributes["gen_ai.response.finish_reasons"] == ("stop",)


@pytest.mark.parametrize("param", ["custom_llm_provider", "reasoning_effort"])
async def test_a_param_that_is_not_text_is_not_recorded(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, param: str
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_params={param: 7}))

    attributes = get_attributes(spans, "chat gpt-6-luna")
    assert attributes["gen_ai.provider.name"] == "openai"
    assert "gen_ai.request.reasoning.level" not in attributes


@pytest.mark.parametrize("responded_model", ["meta-llama/llama-3", "openrouter/meta-llama/llama-3"])
async def test_the_response_model_is_named_as_the_requested_one_is(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, responded_model: str
) -> None:
    fake_litellm(monkeypatch, litellm_response(responded_model=responded_model))

    await run_turn(make_model(litellm_id="openrouter/meta-llama/llama-3"))

    attributes = get_attributes(spans, "chat meta-llama/llama-3")
    assert attributes["gen_ai.response.model"] == "meta-llama/llama-3"


async def test_a_response_that_names_no_model_gives_its_span_none(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)

    await run_turn()

    assert "gen_ai.response.model" not in get_attributes(spans, "chat gpt-6-luna")


async def test_the_sampling_params_of_a_call_are_recorded(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)
    litellm_params = {
        "seed": 7,
        "top_k": 40,
        "top_p": 1,
        "frequency_penalty": 0.5,
        "presence_penalty": -0.5,
        "n": 2,
        "stop": ["secret words"],
    }

    await run_turn(make_model(litellm_params=litellm_params))

    attributes = get_attributes(spans, "chat gpt-6-luna")
    assert attributes["gen_ai.request.seed"] == 7
    assert attributes["gen_ai.request.top_k"] == 40
    assert attributes["gen_ai.request.top_p"] == 1.0
    assert attributes["gen_ai.request.frequency_penalty"] == 0.5
    assert attributes["gen_ai.request.presence_penalty"] == -0.5
    assert attributes["gen_ai.request.choice.count"] == 2
    # Stop sequences are text that a user wrote.
    assert "secret words" not in get_span(spans, "chat gpt-6-luna").to_json()


async def test_one_choice_is_not_recorded_as_a_count(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_params={"n": 1}))

    assert "gen_ai.request.choice.count" not in get_attributes(spans, "chat gpt-6-luna")


class Answer(BaseModel):
    """An output format."""

    text: str


@pytest.mark.parametrize(
    ("response_format", "output_type"),
    [
        ({"type": "text"}, "text"),
        ({"type": "json_object"}, "json"),
        ({"type": "json_schema", "json_schema": {"name": "answer"}}, "json"),
        (Answer, "json"),
        ({"type": "secret words"}, None),
    ],
    ids=["text", "json object", "json schema", "class", "unknown"],
)
async def test_the_output_type_of_a_requested_format_is_recorded(
    spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    response_format: object,
    output_type: str | None,
) -> None:
    fake_litellm(monkeypatch)

    await run_turn(make_model(litellm_params={"response_format": response_format}))

    assert get_attributes(spans, "chat gpt-6-luna").get("gen_ai.output.type") == output_type


async def test_a_param_that_litellm_reads_as_text_is_not_recorded(
    spans: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_litellm(monkeypatch)

    @dataclass
    class LaterParams:  # as if a later LiteLLM read a param that holds text
        user: str = "secret words"
        seed: int = 7

    monkeypatch.setattr(LLMRequestParams, "from_model_parameters", lambda _: LaterParams())

    await run_turn()

    attributes = get_attributes(spans, "chat gpt-6-luna")
    assert attributes["gen_ai.request.seed"] == 7
    assert "gen_ai.request.user" not in attributes
