"""Models: the language models an Agent may use."""

import math
from collections.abc import Mapping
from typing import Any, Self

from pydantic import Field, model_validator

from agent.cost import Cost
from agent.exceptions import AgentFailedError
from agent.messages import Message, TextPart
from agent.strict import StrictModel
from agent.usage import Usage

PRICE_PARAMS = ("input_cost_per_token", "output_cost_per_token")
UNSUPPORTED_PARAMS = ("model", "messages", "stream")


class Completion(StrictModel):
    """What a Model replied to a prompt.

    Attributes:
        message: The assistant Message.
        usage: Tokens consumed by the call.
    """

    message: Message
    usage: Usage


class Model(StrictModel):
    """A language model, reached through LiteLLM.

    Attributes:
        litellm_model_id: The LiteLLM model id, such as "openai/gpt-4o-mini".
        litellm_params: Extra arguments for every LiteLLM call, such as timeouts or prices.
    """

    litellm_model_id: str
    litellm_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _custom_prices_come_in_pairs(self) -> Self:
        given_params = [param for param in PRICE_PARAMS if param in self.litellm_params]
        if len(given_params) == 1:
            missing_param = next(param for param in PRICE_PARAMS if param not in given_params)
            msg = (
                f"Invalid 'litellm_params': sets {given_params[0]!r} "
                f"but not {missing_param!r}; custom prices need both"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _custom_prices_are_numbers_from_zero_up(self) -> Self:
        for param in PRICE_PARAMS:
            if param not in self.litellm_params:
                continue
            price = self.litellm_params[param]
            if not _is_price(price):
                msg = (
                    f"Invalid 'litellm_params': {param!r} must be a number from 0 up, got {price!r}"
                )
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _litellm_params_are_supported(self) -> Self:
        for param in UNSUPPORTED_PARAMS:
            if param in self.litellm_params:
                msg = f"Invalid 'litellm_params': {param!r} is not supported"
                raise ValueError(msg)
        return self

    def with_params(self, litellm_params: Mapping[str, Any]) -> Self:
        """Copy this Model with more LiteLLM arguments.

        Args:
            litellm_params: Extra arguments for every LiteLLM call; they win over the Model's own.

        Returns:
            A copy with the merged arguments.
        """
        return self.model_copy(update={"litellm_params": {**self.litellm_params, **litellm_params}})

    def complete(self, instructions: str, history: list[Message]) -> Completion:
        """Call the Model once and wait for the reply.

        Args:
            instructions: What the Model is told to do, sent as the system message.
            history: The Messages so far, ending with the one to respond to.

        Returns:
            The Model's reply and the tokens it used.

        Raises:
            AgentFailedError: If the reply has no text; the error carries the tokens spent.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        return _to_completion(litellm.completion(**self._request(instructions, history)))

    async def acomplete(self, instructions: str, history: list[Message]) -> Completion:
        """Call the Model once, asynchronously.

        Args:
            instructions: What the Model is told to do, sent as the system message.
            history: The Messages so far, ending with the one to respond to.

        Returns:
            The Model's reply and the tokens it used.

        Raises:
            AgentFailedError: If the reply has no text; the error carries the tokens spent.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm

        return _to_completion(await litellm.acompletion(**self._request(instructions, history)))

    def _request(self, instructions: str, history: list[Message]) -> dict[str, Any]:
        return {
            "model": self.litellm_model_id,
            "messages": [
                {"role": "system", "content": instructions},
                *({"role": message.role, "content": message.text} for message in history),
            ],
            **self.litellm_params,
        }

    def cost(self, usage: Usage) -> Cost:
        """Estimate what a Usage costs on this Model.

        Args:
            usage: The tokens consumed.

        Returns:
            The cost in US dollars; both amounts are None if the Model's prices are unknown.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm
        from litellm.types.utils import PromptTokensDetailsWrapper
        from litellm.types.utils import Usage as LiteLLMUsage

        custom_prices = {
            param: self.litellm_params[param]
            for param in PRICE_PARAMS
            if param in self.litellm_params
        }
        litellm_usage = LiteLLMUsage(
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=usage.cache_read_input_tokens,
                cache_write_tokens=usage.cache_write_input_tokens,
            ),
        )
        try:
            input_usd, output_usd = litellm.cost_per_token(
                model=self.litellm_model_id,
                prompt_tokens=usage.input_tokens,
                completion_tokens=usage.output_tokens,
                custom_cost_per_token=custom_prices or None,
                usage_object=litellm_usage,
            )
        except (litellm.exceptions.ModelNotMappedError, litellm.exceptions.BadRequestError):
            return Cost(input_usd=None, output_usd=None)
        return Cost(input_usd=input_usd, output_usd=output_usd)


def _is_price(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return math.isfinite(value) and value >= 0


def _to_completion(response: Any) -> Completion:
    details = response.usage.prompt_tokens_details
    cache_read = getattr(details, "cached_tokens", None)
    # Some providers send no write count, and then LiteLLM deletes the attribute.
    cache_write = getattr(details, "cache_write_tokens", None)
    usage = Usage(
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        cache_read_input_tokens=cache_read or 0,
        cache_write_input_tokens=cache_write or 0,
    )
    text = response.choices[0].message.content
    if text is None:
        msg = "Cannot read reply: no text"
        raise AgentFailedError(msg, usage=usage)
    message = Message(role="assistant", parts=[TextPart(text=text)])
    return Completion(message=message, usage=usage)
