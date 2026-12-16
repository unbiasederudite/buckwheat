"""The CompletionRunner, which calls a Model."""

import asyncio
import copy
import logging
import re
import time
from typing import Any, Self
from uuid import uuid4

from buckwheat.exceptions import ModelFailedError
from buckwheat.logs import get_log_fields, milliseconds_since
from buckwheat.message import Message
from buckwheat.model.completion import Completion
from buckwheat.model.completion_request import CompletionRequest
from buckwheat.model.litellm_request import build_litellm_request
from buckwheat.model.litellm_response import (
    read_finish_reason,
    read_message_parts,
    read_responded_litellm_id,
    read_spend,
)
from buckwheat.model.model_call import ModelCall
from buckwheat.model.model_call_budget import ModelCallBudget
from buckwheat.model.model_call_ledger import ModelCallLedger
from buckwheat.model.model_call_span import (
    set_finish_reason,
    set_response_attributes,
    set_tool_call_names,
    start_model_call_span,
)
from buckwheat.model.tool_definition import TOOL_NAME_PATTERN

logger = logging.getLogger(__name__)


class CompletionRunner:
    """What calls a Model and records each call."""

    def __init__(self) -> None:
        """Create a CompletionRunner with an empty record of calls."""
        self._model_call_ledger = ModelCallLedger()
        self._model_call_budget: ModelCallBudget | None = None

    @property
    def model_calls(self) -> list[ModelCall]:
        """The calls made through this CompletionRunner and its copies, in order."""
        return self._model_call_ledger.calls

    def with_model_call_budget(self, max_calls: int) -> Self:
        """Copy the CompletionRunner with a limit on further calls.

        Args:
            max_calls: The most calls the copy allows from now on.

        Returns:
            The copy; its calls are recorded in this CompletionRunner too.
        """
        # Shallow: the copy shares the ledger, so a call made through either is in both.
        # Only the copy refuses a call, and it counts only the calls made after it.
        budgeted = copy.copy(self)
        budgeted._model_call_budget = ModelCallBudget(self._model_call_ledger, max_calls)
        return budgeted

    def run(self, request: CompletionRequest) -> Completion:
        """Call the Model once.

        Args:
            request: What the Model is asked.

        Returns:
            The Completion of the call.

        Raises:
            ModelFailedError: If the call limit is reached or the response cannot be used.
            Exception: LiteLLM's errors pass through unchanged.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        if self._model_call_budget is not None:
            self._model_call_budget.check()
        with start_model_call_span(request) as span:
            started = time.monotonic()
            try:
                response = litellm.completion(**build_litellm_request(request))
            except Exception as error:
                logger.warning(
                    "model_call_finished",
                    extra={
                        **get_log_fields(),
                        "status": "failed",
                        "requested_litellm_id": request.model.litellm_id,
                        "duration_ms": milliseconds_since(started),
                    },
                    exc_info=error,
                )
                raise
            response_fields: dict[str, Any] = {}  # What is known of the response, also if unusable.
            try:
                call = self._record_call(response, request.model.litellm_id)
                response_fields = {"responded_model_id": call.model_id, **call.spend.model_dump()}
                set_response_attributes(span, request.model, response, call)
                response_fields["finish_reason"] = read_finish_reason(response)
                set_finish_reason(span, response_fields["finish_reason"])
                message = Message(
                    id=call.message_id, role="assistant", parts=read_message_parts(response)
                )
                response_fields["tool_call_names"] = _read_tool_call_names(message)
                set_tool_call_names(span, response_fields["tool_call_names"])
            except ModelFailedError as error:
                logger.warning(
                    "model_call_finished",
                    extra={
                        **get_log_fields(),
                        "status": "failed",
                        "requested_litellm_id": request.model.litellm_id,
                        **response_fields,
                        "duration_ms": milliseconds_since(started),
                    },
                    exc_info=error,
                )
                raise
            logger.debug(
                "model_call_finished",
                extra={
                    **get_log_fields(),
                    "status": "completed",
                    "requested_litellm_id": request.model.litellm_id,
                    **response_fields,
                    "duration_ms": milliseconds_since(started),
                },
            )
            return Completion(message, call)

    async def arun(self, request: CompletionRequest) -> Completion:
        """Call the Model once, asynchronously.

        Args:
            request: What the Model is asked.

        Returns:
            The Completion of the call.

        Raises:
            ModelFailedError: If the call limit is reached or the response cannot be used.
            Exception: LiteLLM's errors pass through unchanged.
            asyncio.CancelledError: If cancelled while the Model is called.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        if self._model_call_budget is not None:
            self._model_call_budget.check()
        with start_model_call_span(request) as span:
            started = time.monotonic()
            try:
                response = await litellm.acompletion(**build_litellm_request(request))
            except (Exception, asyncio.CancelledError) as error:
                cancelled = isinstance(error, asyncio.CancelledError)
                logger.log(
                    logging.DEBUG if cancelled else logging.WARNING,
                    "model_call_finished",
                    extra={
                        **get_log_fields(),
                        "status": "cancelled" if cancelled else "failed",
                        "requested_litellm_id": request.model.litellm_id,
                        "duration_ms": milliseconds_since(started),
                    },
                    exc_info=None if cancelled else error,
                )
                raise
            response_fields: dict[str, Any] = {}  # What is known of the response, also if unusable.
            try:
                call = self._record_call(response, request.model.litellm_id)
                response_fields = {"responded_model_id": call.model_id, **call.spend.model_dump()}
                set_response_attributes(span, request.model, response, call)
                response_fields["finish_reason"] = read_finish_reason(response)
                set_finish_reason(span, response_fields["finish_reason"])
                message = Message(
                    id=call.message_id, role="assistant", parts=read_message_parts(response)
                )
                response_fields["tool_call_names"] = _read_tool_call_names(message)
                set_tool_call_names(span, response_fields["tool_call_names"])
            except ModelFailedError as error:
                logger.warning(
                    "model_call_finished",
                    extra={
                        **get_log_fields(),
                        "status": "failed",
                        "requested_litellm_id": request.model.litellm_id,
                        **response_fields,
                        "duration_ms": milliseconds_since(started),
                    },
                    exc_info=error,
                )
                raise
            logger.debug(
                "model_call_finished",
                extra={
                    **get_log_fields(),
                    "status": "completed",
                    "requested_litellm_id": request.model.litellm_id,
                    **response_fields,
                    "duration_ms": milliseconds_since(started),
                },
            )
            return Completion(message, call)

    def _record_call(self, response: Any, requested_litellm_id: str) -> ModelCall:
        # Before the message is read: the spend is kept if the message is bad.
        responded_litellm_id = read_responded_litellm_id(response) or requested_litellm_id
        # Without the provider.
        responded_model_id = responded_litellm_id.rpartition("/")[-1] or responded_litellm_id
        spend = read_spend(response)
        return self._model_call_ledger.record(responded_model_id, uuid4().hex, spend)


def _read_tool_call_names(message: Message) -> list[str]:
    # The model writes these names: one that no Tool could have may be any text, so it is not
    # logged or traced.
    return [
        part.tool_name if re.fullmatch(TOOL_NAME_PATTERN, part.tool_name) else "<invalid>"
        for part in message.parts
        if part.type == "tool_call"
    ]
