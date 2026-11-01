"""Models: the language models an Agent may use."""

import math
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.cost import Cost
from agent.usage import Usage

_PRICE_PARAMS = ("input_cost_per_token", "output_cost_per_token")


class Model(BaseModel):
    """A language model, reached through LiteLLM.

    Attributes:
        litellm_model_id: The LiteLLM model id, such as "openai/gpt-4o-mini".
        litellm_params: Extra arguments passed to every LiteLLM call, such as temperature.
    """

    model_config = ConfigDict(frozen=True)

    litellm_model_id: str
    litellm_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _custom_prices_come_in_pairs(self) -> Self:
        given_params = [param for param in _PRICE_PARAMS if param in self.litellm_params]
        if len(given_params) == 1:
            missing_param = next(param for param in _PRICE_PARAMS if param not in given_params)
            msg = (
                f"litellm_params sets {given_params[0]!r} but not {missing_param!r}; "
                "custom prices need both"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _custom_prices_are_numbers_from_zero_up(self) -> Self:
        for param in _PRICE_PARAMS:
            if param not in self.litellm_params:
                continue
            price = self.litellm_params[param]
            if not _is_price(price):
                msg = f"litellm_params {param!r} must be a number from 0 up, got {price!r}"
                raise ValueError(msg)
        return self

    def cost(self, usage: Usage) -> Cost:
        """Estimate what a Usage costs on this Model.

        Args:
            usage: The tokens consumed.

        Returns:
            The cost in US dollars; both amounts are None if the Model's prices are unknown.
            Cached input tokens use LiteLLM's cache rates, except with custom prices.
        """
        # Imported here so that importing this module does not load LiteLLM.
        import litellm
        from litellm.types.utils import PromptTokensDetailsWrapper
        from litellm.types.utils import Usage as LiteLLMUsage

        custom_prices = {
            param: self.litellm_params[param]
            for param in _PRICE_PARAMS
            if param in self.litellm_params
        }
        litellm_usage = LiteLLMUsage(
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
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
