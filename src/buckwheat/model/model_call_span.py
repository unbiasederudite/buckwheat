"""The functions that describe a model call on its span."""

import sys
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import asdict
from typing import Any

from opentelemetry.trace import Span, SpanKind
from opentelemetry.util.types import AttributeValue

from buckwheat.model.completion_request import CompletionRequest
from buckwheat.model.model import Model
from buckwheat.model.model_call import ModelCall
from buckwheat.model.spend_attributes import get_spend_attributes
from buckwheat.tracing import start_as_current_span

# OpenTelemetry's output types, by the type of LiteLLM's `response_format`.
_OUTPUT_TYPES = {"text": "text", "json_object": "json", "json_schema": "json"}


def start_model_call_span(request: CompletionRequest) -> AbstractContextManager[Span]:
    """Start the span of a model call.

    Args:
        request: What the Model is asked.

    Returns:
        The context manager of the span.
    """
    litellm_params = request.model.litellm_params
    provider, requested_model_id = _split_litellm_id(request.model)
    attributes: dict[str, AttributeValue] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": requested_model_id,
    }
    if request.tools:
        # Names only: descriptions and parameters are content.
        attributes["buckwheat.offered_tool_names"] = list(request.tools)
    if provider:
        attributes["gen_ai.provider.name"] = _to_provider_name(provider)
    reasoning_effort = litellm_params.get("reasoning_effort")
    if isinstance(reasoning_effort, str):
        attributes["gen_ai.request.reasoning.level"] = reasoning_effort
    attributes.update(_to_param_attributes(litellm_params))
    if output_type := _to_output_type(litellm_params.get("response_format")):
        attributes["gen_ai.output.type"] = output_type
    return start_as_current_span(f"chat {requested_model_id}", attributes, SpanKind.CLIENT)


def set_response_attributes(span: Span, model: Model, response: Any, call: ModelCall) -> None:
    """Set the attributes of a response on the span of its call.

    Args:
        span: The span of the call.
        model: The Model that was called.
        response: The LiteLLM response.
        call: The record of the call.
    """
    attributes = get_spend_attributes(call.spend)
    # Only here: OpenTelemetry has no cache tokens on the span of a Turn.
    if call.spend.cache_read_tokens:
        attributes["gen_ai.usage.cache_read.input_tokens"] = call.spend.cache_read_tokens
    if call.spend.cache_write_tokens:
        attributes["gen_ai.usage.cache_write.input_tokens"] = call.spend.cache_write_tokens
    # As the response names it, without the provider; left out if it names none.
    responded_litellm_id = getattr(response, "model", None)
    if isinstance(responded_litellm_id, str) and responded_litellm_id:
        provider, _ = _split_litellm_id(model)
        attributes["gen_ai.response.model"] = responded_litellm_id.removeprefix(f"{provider}/")
    if isinstance(response_id := getattr(response, "id", None), str):
        attributes["gen_ai.response.id"] = response_id
    span.set_attributes(attributes)


def set_finish_reason(span: Span, finish_reason: str | None) -> None:
    """Set why the model stopped on the span of its call.

    Args:
        span: The span of the call.
        finish_reason: Why the model stopped; None if the response has none.
    """
    if finish_reason is not None:
        span.set_attribute("gen_ai.response.finish_reasons", [finish_reason])


def set_tool_call_names(span: Span, tool_call_names: list[str]) -> None:
    """Set the names of the Tools the model asked to call on the span of its call.

    Args:
        span: The span of the call.
        tool_call_names: The names; nothing is set if there are none.
    """
    if tool_call_names:
        span.set_attribute("buckwheat.tool_call_names", tool_call_names)


def _split_litellm_id(model: Model) -> tuple[str, str]:
    # The provider, "" if the id names none, and the id of the model at that provider.
    custom_provider = model.litellm_params.get("custom_llm_provider")
    if isinstance(custom_provider, str) and custom_provider:
        # LiteLLM routes by this one, and takes a prefix off the id only if it repeats it.
        return custom_provider, model.litellm_id.removeprefix(f"{custom_provider}/")
    provider, separator, model_id = model.litellm_id.partition("/")
    return (provider, model_id) if separator else ("", model.litellm_id)


def _to_param_attributes(litellm_params: Mapping[str, Any]) -> dict[str, AttributeValue]:
    # LiteLLM reads the params under the names OpenTelemetry has for them. It can fail on an odd
    # value, which is left for the call to judge.
    try:
        # Imported here so that importing this module does not load LiteLLM.
        from litellm.integrations.otel import LLMRequestParams

        request_params = asdict(LLMRequestParams.from_model_parameters(litellm_params))
    except Exception:
        request_params = {}
    choice_count = litellm_params.get("n")  # not read by LiteLLM
    request_params["choice.count"] = None if choice_count == 1 else choice_count
    # Numbers only: text, such as stop sequences, is content. Not nan, infinity or a number too
    # large for a span.
    return {
        f"gen_ai.request.{name}": value
        for name, value in request_params.items()
        if isinstance(value, int | float) and abs(value) < sys.maxsize
    }


def _to_output_type(response_format: object) -> str | None:
    # A class is a schema, which LiteLLM sends as a JSON one.
    if isinstance(response_format, type):
        return "json"
    if isinstance(response_format, dict):
        format_type = response_format.get("type")
        return _OUTPUT_TYPES.get(format_type) if isinstance(format_type, str) else None
    return None


def _to_provider_name(provider: str) -> str:
    # LiteLLM knows OpenTelemetry's names of its providers. If a later version lacks or changes
    # the function, name the provider as LiteLLM does rather than fail the call.
    try:
        # Imported here so that importing this module does not load LiteLLM.
        from litellm.integrations.otel import resolve_provider

        return resolve_provider(provider)
    except Exception:
        return provider
